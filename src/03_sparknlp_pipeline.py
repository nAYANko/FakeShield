"""
Stage 3b - SparkNLP pipeline (lemmatised TF-IDF and transformer embeddings).

Requires internet on first run (downloads the Spark NLP jar and pretrained
models, then caches them in ~/cache_pretrained):
    pip install spark-nlp==7.0.0          # matches pyspark 4.0.1 / Scala 2.13
    python src/03_sparknlp_pipeline.py --experiment lemma
    python src/03_sparknlp_pipeline.py --experiment bert --sample 0.3

Experiments (results merged into reports/metrics.json -> "extra_models"):
  lemma : DocumentAssembler > SentenceDetector > Tokenizer > Normalizer >
          Lemmatizer > StopWordsCleaner > Finisher > TF-IDF > Logistic Regression
          (the stage order defined in the SRS / progress deck, slide 9)
  bert  : DocumentAssembler > BertSentenceEmbeddings (small BERT) >
          EmbeddingsFinisher > Logistic Regression
          (contextual embeddings; the article is truncated to its first
           --max-words words because BERT reads at most 512 tokens)

`--sample` trains on a fraction of the training split so BERT fits on a
laptop; the test sets are always scored in full.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pyspark.ml import Pipeline  # noqa: E402
from pyspark.ml.classification import LogisticRegression  # noqa: E402
from pyspark.ml.feature import CountVectorizer, IDF  # noqa: E402
from pyspark.ml.functions import array_to_vector  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402
from common import MODELS, PROCESSED, REPORTS, SEED, get_spark  # noqa: E402

_spec = __import__("importlib.util").util.spec_from_file_location(
    "train", os.path.join(os.path.dirname(os.path.abspath(__file__)), "02_train_baselines.py"))
_train = __import__("importlib.util").util.module_from_spec(_spec); _spec.loader.exec_module(_train)
scores, throughput = _train.scores, _train.throughput

SPARKNLP_PKG = os.environ.get("SPARKNLP_PACKAGE", "com.johnsnowlabs.nlp:spark-nlp_2.13:7.0.0")


def lemma_pipeline():
    from sparknlp.base import DocumentAssembler, Finisher
    from sparknlp.annotator import (SentenceDetector, Tokenizer, Normalizer,
                                    LemmatizerModel, StopWordsCleaner)
    return Pipeline(stages=[
        DocumentAssembler().setInputCol("clean_text").setOutputCol("document"),
        SentenceDetector().setInputCols(["document"]).setOutputCol("sentence"),
        Tokenizer().setInputCols(["sentence"]).setOutputCol("token"),
        Normalizer().setInputCols(["token"]).setOutputCol("normal").setLowercase(True),
        LemmatizerModel.pretrained("lemma_antbnc", "en").setInputCols(["normal"]).setOutputCol("lemma"),
        StopWordsCleaner.pretrained("stopwords_en", "en").setInputCols(["lemma"]).setOutputCol("clean_lemma"),
        Finisher().setInputCols(["clean_lemma"]).setOutputCols(["lemmas"]).setCleanAnnotations(True),
        CountVectorizer(inputCol="lemmas", outputCol="tf", vocabSize=50000, minDF=5.0),
        IDF(inputCol="tf", outputCol="features"),
        LogisticRegression(maxIter=100, regParam=0.01),
    ])


def bert_pipeline(model_name):
    from sparknlp.base import DocumentAssembler, EmbeddingsFinisher
    from sparknlp.annotator import BertSentenceEmbeddings
    return Pipeline(stages=[
        DocumentAssembler().setInputCol("bert_text").setOutputCol("document"),
        BertSentenceEmbeddings.pretrained(model_name, "en").setInputCols(["document"])
            .setOutputCol("sentence_embeddings").setMaxSentenceLength(256).setBatchSize(16),
        EmbeddingsFinisher().setInputCols(["sentence_embeddings"]).setOutputCols(["emb"])
            .setOutputAsVector(True),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", choices=["lemma", "bert"], default="lemma")
    ap.add_argument("--sample", type=float, default=1.0)
    ap.add_argument("--max-words", type=int, default=200)
    ap.add_argument("--bert-model", default="sent_small_bert_L4_256")
    ap.add_argument("--memory", default="8g")
    a = ap.parse_args()

    os.environ["SPARK_DRIVER_MEMORY"] = a.memory
    spark = get_spark("FakeShield-03-sparknlp", {
        "spark.jars.packages": SPARKNLP_PKG,
        "spark.serializer": "org.apache.spark.serializer.KryoSerializer",
        "spark.kryoserializer.buffer.max": "2000M",
    })
    isot = spark.read.parquet(os.path.join(PROCESSED, "isot_clean.parquet"))
    mc = spark.read.parquet(os.path.join(PROCESSED, "mcintire_clean.parquet"))
    train = isot.filter("split = 'train'")
    if a.sample < 1.0:
        train = train.sampleBy("label", {0: a.sample, 1: a.sample}, seed=SEED)
    test = isot.filter("split = 'test'")

    t0 = time.time()
    if a.experiment == "lemma":
        name, model = "SparkNLP lemma TF-IDF + LR", lemma_pipeline().fit(train)
        save_as = "sparknlp_lemma_lr"
    else:
        trunc = lambda df: df.withColumn(  # noqa: E731
            "bert_text", F.array_join(F.slice(F.split("clean_text", " "), 1, a.max_words), " "))
        embed = bert_pipeline(a.bert_model).fit(trunc(train))
        prep = lambda df: embed.transform(trunc(df)).withColumn("features", F.col("emb")[0])  # noqa: E731
        lr = LogisticRegression(maxIter=200, regParam=0.01).fit(prep(train).cache())
        name = f"SparkNLP {a.bert_model} + LR"
        save_as = "sparknlp_bert_lr"

        class _M:  # small wrapper so scoring code is shared
            def transform(self, df):
                return lr.transform(prep(df))
        model = _M()
    fit_s = round(time.time() - t0, 1)

    res = {"fit_seconds": fit_s, "train_fraction": a.sample,
           "isot_test": scores(model.transform(test)),
           "mcintire_cross_dataset": scores(model.transform(mc)),
           "throughput_docs_per_sec": throughput(model, test.select("clean_text", "label"))}
    if a.experiment == "lemma":
        model.write().overwrite().save(os.path.join(MODELS, save_as))
    print(json.dumps(res, indent=1))

    path = os.path.join(REPORTS, "metrics.json")
    m = json.load(open(path)) if os.path.exists(path) else {}
    m.setdefault("extra_models", {})[name] = res
    json.dump(m, open(path, "w"), indent=2)
    spark.stop()


if __name__ == "__main__":
    main()
