"""
Stage 3a - Dense embeddings with Spark MLlib Word2Vec (runs with no extra jars).

Trains distributed Word2Vec on the ISOT training split, represents each
article as the mean of its word vectors, and fits Logistic Regression.
This is the dense-embedding counterpart to the sparse TF-IDF baselines;
src/03_sparknlp_pipeline.py adds SparkNLP lemmatisation and BERT embeddings.

Results are merged into reports/metrics.json under "extra_models".
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pyspark.ml import Pipeline  # noqa: E402
from pyspark.ml.classification import LogisticRegression  # noqa: E402
from pyspark.ml.feature import RegexTokenizer, StandardScaler, StopWordsRemover, Word2Vec  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402
from common import MODELS, PROCESSED, REPORTS, SEED, get_spark  # noqa: E402

_spec = __import__("importlib.util").util.spec_from_file_location(
    "train", os.path.join(os.path.dirname(os.path.abspath(__file__)), "02_train_baselines.py"))
_train = __import__("importlib.util").util.module_from_spec(_spec); _spec.loader.exec_module(_train)
scores, throughput = _train.scores, _train.throughput


def main():
    spark = get_spark("FakeShield-03-word2vec")
    isot = spark.read.parquet(os.path.join(PROCESSED, "isot_clean.parquet"))
    mc = spark.read.parquet(os.path.join(PROCESSED, "mcintire_clean.parquet")).cache()
    train, test = isot.filter("split = 'train'").cache(), isot.filter("split = 'test'").cache()

    pipe = Pipeline(stages=[
        RegexTokenizer(inputCol="clean_text", outputCol="tokens", pattern=r"\s+", minTokenLength=2),
        StopWordsRemover(inputCol="tokens", outputCol="filtered"),
        Word2Vec(inputCol="filtered", outputCol="w2v", vectorSize=150, minCount=5,
                 windowSize=5, maxIter=1, numPartitions=4, seed=SEED),
        StandardScaler(inputCol="w2v", outputCol="features"),
        LogisticRegression(maxIter=200, regParam=0.01),
    ])
    t0 = time.time()
    model = pipe.fit(train)
    fit_s = round(time.time() - t0, 1)
    model.write().overwrite().save(os.path.join(MODELS, "word2vec_lr"))
    res = {
        "description": "Spark MLlib Word2Vec (150-d, trained on ISOT train) mean-pooled + Logistic Regression",
        "fit_seconds": fit_s,
        "isot_test": scores(model.transform(test)),
        "mcintire_cross_dataset": scores(model.transform(mc)),
        "throughput_docs_per_sec": throughput(model, test.select("clean_text", "label")),
    }
    print(json.dumps(res, indent=1))

    path = os.path.join(REPORTS, "metrics.json")
    m = json.load(open(path)) if os.path.exists(path) else {}
    m.setdefault("extra_models", {})["Word2Vec + LR"] = res
    json.dump(m, open(path, "w"), indent=2)
    spark.stop()


if __name__ == "__main__":
    main()
