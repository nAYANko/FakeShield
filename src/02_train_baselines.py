"""
Stage 2 - Baseline models with Spark MLlib.

Experiments (all numbers are written to reports/metrics.json):
  A. Main comparison on cleaned ISOT  : TF-IDF + {Naive Bayes, Logistic Regression, Random Forest}
     hyper-parameters chosen on the validation split, scored once on the test split.
  B. Leakage ablation                 : same LR on text with vs. without publisher artefacts,
                                        plus a one-line rule "contains (Reuters) => real".
  C. Cross-dataset generalisation     : ISOT-trained models scored on McIntire (unseen source),
                                        McIntire-trained LR scored on ISOT, and a combined model.
  D. Throughput                       : articles/second for each fitted pipeline (local mode).

Fitted pipelines are saved to models/<name>/ and are loaded by the streaming job.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pyspark.ml import Pipeline, PipelineModel  # noqa: E402
from pyspark.ml.classification import LogisticRegression, NaiveBayes, RandomForestClassifier  # noqa: E402
from pyspark.ml.evaluation import BinaryClassificationEvaluator  # noqa: E402
from pyspark.ml.feature import CountVectorizer, IDF, RegexTokenizer, StopWordsRemover  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402
from common import MODELS, PROCESSED, REPORTS, SEED, get_spark  # noqa: E402

VOCAB = int(os.environ.get("VOCAB_SIZE", 50000))


def feature_stages(input_col="clean_text"):
    return [
        RegexTokenizer(inputCol=input_col, outputCol="tokens", pattern=r"\s+", minTokenLength=2),
        StopWordsRemover(inputCol="tokens", outputCol="filtered"),
        CountVectorizer(inputCol="filtered", outputCol="tf", vocabSize=VOCAB, minDF=5.0),
        IDF(inputCol="tf", outputCol="features"),
    ]


def scores(pred, label_col="label"):
    """Accuracy / precision / recall / F1 with FAKE (=1) as the positive class."""
    cm = {(int(r[label_col]), int(r["prediction"])): r["count"]
          for r in pred.groupBy(label_col, "prediction").count().collect()}
    tp, fp = cm.get((1, 1), 0), cm.get((0, 1), 0)
    fn, tn = cm.get((1, 0), 0), cm.get((0, 0), 0)
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    # macro-F1 (also counts the REAL class)
    prec0 = tn / (tn + fn) if tn + fn else 0.0
    rec0 = tn / (tn + fp) if tn + fp else 0.0
    f10 = 2 * prec0 * rec0 / (prec0 + rec0) if prec0 + rec0 else 0.0
    out = {
        "n": n, "accuracy": (tp + tn) / n, "precision": prec, "recall": rec, "f1": f1,
        "macro_f1": (f1 + f10) / 2,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    if "probability" in pred.columns:
        # Use P(fake), not rawPrediction: NaiveBayes' raw scores are log-likelihoods,
        # whose 2nd element alone does not rank articles by posterior probability.
        out["roc_auc"] = BinaryClassificationEvaluator(
            labelCol=label_col, rawPredictionCol="probability", metricName="areaUnderROC"
        ).evaluate(pred)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def tune(name, make_clf, grid, train_f, val_f):
    """Fit each candidate on train features, keep the best macro-F1 on validation."""
    best, best_f1, trials = None, -1.0, []
    for params in grid:
        t0 = time.time()
        model = make_clf(**params).fit(train_f)
        s = scores(model.transform(val_f))
        trials.append({"params": params, "val_macro_f1": s["macro_f1"], "fit_seconds": round(time.time() - t0, 1)})
        print(f"  {name} {params} -> val macro-F1 {s['macro_f1']:.4f}")
        if s["macro_f1"] > best_f1:
            best, best_f1 = (model, params), s["macro_f1"]
    return best[0], best[1], trials


def throughput(model, df):
    df = df.cache(); n = df.count()
    t0 = time.time(); model.transform(df).select("prediction").write.format("noop").mode("overwrite").save()
    return round(n / (time.time() - t0), 1)


def main():
    spark = get_spark("FakeShield-02-train")
    isot = spark.read.parquet(os.path.join(PROCESSED, "isot_clean.parquet"))
    mc = spark.read.parquet(os.path.join(PROCESSED, "mcintire_clean.parquet"))
    train, val, test = (isot.filter(F.col("split") == s).cache() for s in ("train", "val", "test"))
    results = {"vocab_size": VOCAB, "split_sizes": {"train": train.count(), "val": val.count(), "test": test.count(), "mcintire": mc.count()}}

    # ---------------- A. main comparison ----------------
    print("Fitting TF-IDF features on the training split ...")
    t0 = time.time()
    feat = Pipeline(stages=feature_stages()).fit(train)
    feat_secs = round(time.time() - t0, 1)
    tr_f, va_f = feat.transform(train).cache(), feat.transform(val).cache()
    tr_f.count(); va_f.count()

    candidates = {
        "naive_bayes": (lambda **p: NaiveBayes(modelType="multinomial", **p),
                        [{"smoothing": s} for s in (0.1, 0.5, 1.0)]),
        "logistic_regression": (lambda **p: LogisticRegression(maxIter=100, **p),
                                [{"regParam": r, "elasticNetParam": e} for r in (0.001, 0.01, 0.1) for e in (0.0,)]),
        "random_forest": (lambda **p: RandomForestClassifier(seed=SEED, subsamplingRate=0.8,
                                                             featureSubsetStrategy="sqrt", **p),
                          [{"numTrees": 100, "maxDepth": d} for d in (10, 20)]),
    }
    results["main"] = {}
    fitted = {}
    for name, (make, grid) in candidates.items():
        print(f"Tuning {name} ...")
        t0 = time.time()
        clf_model, params, trials = tune(name, make, grid, tr_f, va_f)
        full = PipelineModel(stages=feat.stages + [clf_model])
        test_s = scores(full.transform(test))
        mc_s = scores(full.transform(mc))
        full.write().overwrite().save(os.path.join(MODELS, name))
        fitted[name] = full
        results["main"][name] = {
            "best_params": params, "tuning": trials, "tuning_seconds": round(time.time() - t0, 1),
            "isot_test": test_s, "mcintire_cross_dataset": mc_s,
            "throughput_docs_per_sec": throughput(full, test.select("clean_text", "label")),
        }
        print(f"  {name}: ISOT test acc {test_s['accuracy']:.4f} | McIntire acc {mc_s['accuracy']:.4f}")
    results["feature_fit_seconds"] = feat_secs

    # Most indicative words from the logistic regression
    lr = fitted["logistic_regression"].stages[-1]
    vocab = fitted["logistic_regression"].stages[2].vocabulary
    coefs = lr.coefficients.toArray()
    order = coefs.argsort()
    results["lr_top_terms"] = {
        "fake": [(vocab[i], round(float(coefs[i]), 3)) for i in order[::-1][:25]],
        "real": [(vocab[i], round(float(coefs[i]), 3)) for i in order[:25]],
    }

    # ---------------- B. leakage ablation ----------------
    print("Leakage ablation ...")
    lr_params = results["main"]["logistic_regression"]["best_params"]
    leaky = Pipeline(stages=feature_stages("leaky_text") + [LogisticRegression(maxIter=100, **lr_params)]).fit(train)
    rule = test.withColumn("prediction", F.when(F.col("text").rlike(r"\(Reuters\)"), 0.0).otherwise(1.0))
    rule_mc = mc.withColumn("prediction", F.when(F.col("text").rlike(r"\(Reuters\)"), 0.0).otherwise(1.0))
    results["leakage_ablation"] = {
        "rule_contains_reuters_tag": {"isot_test": scores(rule), "mcintire": scores(rule_mc)},
        "lr_on_raw_text_with_artefacts": {"isot_test": scores(leaky.transform(test)),
                                          "mcintire": scores(leaky.transform(mc))},
        "lr_on_cleaned_text": {"isot_test": results["main"]["logistic_regression"]["isot_test"],
                               "mcintire": results["main"]["logistic_regression"]["mcintire_cross_dataset"]},
    }

    # ---------------- C. cross-dataset ----------------
    print("Cross-dataset experiments ...")
    mc_train, mc_test = mc.randomSplit([0.8, 0.2], seed=SEED)
    mc_train, mc_test = mc_train.cache(), mc_test.cache()
    lr_stage = lambda: LogisticRegression(maxIter=100, **lr_params)  # noqa: E731
    mc_model = Pipeline(stages=feature_stages() + [lr_stage()]).fit(mc_train)
    combined = Pipeline(stages=feature_stages() + [lr_stage()]).fit(
        train.select("clean_text", "label").unionByName(mc_train.select("clean_text", "label")))
    combined.write().overwrite().save(os.path.join(MODELS, "logistic_regression_combined"))
    results["cross_dataset"] = {
        "train_isot__test_isot": results["main"]["logistic_regression"]["isot_test"],
        "train_isot__test_mcintire_holdout": scores(fitted["logistic_regression"].transform(mc_test)),
        "train_mcintire__test_mcintire_holdout": scores(mc_model.transform(mc_test)),
        "train_mcintire__test_isot": scores(mc_model.transform(test)),
        "train_combined__test_isot": scores(combined.transform(test)),
        "train_combined__test_mcintire_holdout": scores(combined.transform(mc_test)),
        "mcintire_split": {"train": mc_train.count(), "holdout": mc_test.count()},
    }

    os.makedirs(REPORTS, exist_ok=True)
    old_path = os.path.join(REPORTS, "metrics.json")
    if os.path.exists(old_path):  # keep results added by the 03_* scripts
        results["extra_models"] = json.load(open(old_path)).get("extra_models", {})
    with open(os.path.join(REPORTS, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: v for k, v in results.items() if k != "lr_top_terms"}, indent=1)[:6000])
    spark.stop()


if __name__ == "__main__":
    main()
