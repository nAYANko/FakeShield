"""
Stage 4b - Real-time classification with Spark Structured Streaming.

  Kafka `news-stream`  ->  parse JSON  ->  same cleaning as training (common.py)
  ->  saved MLlib PipelineModel  ->  P(fake)  ->  sinks:
        * streaming/predictions/   (Parquet, read by the Streamlit dashboard)
        * streaming/batch_metrics/ (per-micro-batch size and processing time)
        * Kafka `news-predictions` (optional, --kafka-out)

Run with Kafka (needs the spark-sql-kafka connector, fetched automatically):
  python src/05_stream_classifier.py --source kafka --model logistic_regression
Run without Kafka (watches streaming/inbox/ for JSON-lines files):
  python src/05_stream_classifier.py --source file
"""
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyspark  # noqa: E402
from pyspark.ml import PipelineModel  # noqa: E402
from pyspark.ml.functions import vector_to_array  # noqa: E402
from pyspark.sql import functions as F, types as T  # noqa: E402
from common import MIN_WORDS, MODELS, STREAM_DIR, clean_text_col, get_spark, word_count  # noqa: E402

EVENT_SCHEMA = T.StructType([
    T.StructField("id", T.StringType()),
    T.StructField("title", T.StringType()),
    T.StructField("text", T.StringType()),
    T.StructField("source", T.StringType()),
    T.StructField("url", T.StringType()),
    T.StructField("true_label", T.IntegerType()),
    T.StructField("sent_at", T.StringType()),
])


def kafka_package():
    scala = "2.13" if pyspark.__version__.startswith("4") else "2.12"
    return f"org.apache.spark:spark-sql-kafka-0-10_{scala}:{pyspark.__version__}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["kafka", "file"], default="kafka")
    ap.add_argument("--bootstrap", default=os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092"))
    ap.add_argument("--topic", default="news-stream")
    ap.add_argument("--kafka-out", default="", help="optional output topic, e.g. news-predictions")
    ap.add_argument("--model", default="logistic_regression")
    ap.add_argument("--trigger", default="2 seconds")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--reset", action="store_true", help="delete previous predictions/checkpoints")
    a = ap.parse_args()

    out_dir = os.path.join(STREAM_DIR, "predictions")
    metrics_dir = os.path.join(STREAM_DIR, "batch_metrics")
    ckpt = os.path.join(STREAM_DIR, "checkpoints", a.source)
    if a.reset:
        for d in (out_dir, metrics_dir, os.path.join(STREAM_DIR, "checkpoints")):
            shutil.rmtree(d, ignore_errors=True)
    os.makedirs(metrics_dir, exist_ok=True)

    conf = {"spark.jars.packages": kafka_package()} if a.source == "kafka" or a.kafka_out else {}
    spark = get_spark("FakeShield-05-stream", conf)
    model = PipelineModel.load(os.path.join(MODELS, a.model))
    print(f"[stream] loaded model '{a.model}', source={a.source}")

    if a.source == "kafka":
        raw = (spark.readStream.format("kafka")
               .option("kafka.bootstrap.servers", a.bootstrap)
               .option("subscribe", a.topic)
               .option("startingOffsets", "latest")
               .option("failOnDataLoss", "false")
               .load())
        events = raw.select(F.from_json(F.col("value").cast("string"), EVENT_SCHEMA).alias("e"),
                            F.col("timestamp").alias("kafka_ts")).select("e.*", "kafka_ts")
    else:
        inbox = os.path.join(STREAM_DIR, "inbox")
        os.makedirs(inbox, exist_ok=True)
        events = (spark.readStream.schema(EVENT_SCHEMA).option("maxFilesPerTrigger", 20).json(inbox)
                  .withColumn("kafka_ts", F.lit(None).cast("timestamp")))

    events = (events
              .withColumn("sent_ts", F.to_timestamp("sent_at"))
              .withColumn("ingest_ts", F.coalesce("kafka_ts", "sent_ts"))
              .withColumn("clean_text", clean_text_col(F.col("title"), F.col("text")))
              # Same minimum-length rule as training (01_clean_data.py drops < MIN_WORDS),
              # so a live article is only scored if it resembles the inputs the model was
              # fitted on. Short RSS summaries are skipped rather than scored blind.
              .withColumn("n_words", word_count(F.col("clean_text")))
              .filter(F.col("n_words") >= MIN_WORDS))

    def process(batch_df, batch_id):
        t0 = time.time()
        scored = model.transform(batch_df)
        scored = (scored
                  .withColumn("p_fake", vector_to_array("probability")[1])
                  .withColumn("prediction", (F.col("p_fake") >= a.threshold).cast("int"))
                  .withColumn("label", F.when(F.col("prediction") == 1, "FAKE").otherwise("REAL"))
                  .withColumn("confidence", F.greatest("p_fake", 1 - F.col("p_fake")))
                  .withColumn("processed_ts", F.current_timestamp())
                  .withColumn("latency_ms",
                              (F.unix_micros("processed_ts") - F.unix_micros("sent_ts")) / 1000.0)
                  .withColumn("batch_id", F.lit(batch_id))
                  .withColumn("model", F.lit(a.model))
                  .select("id", "title", "source", "url", "true_label", "prediction", "label",
                          "p_fake", "confidence", "sent_ts", "ingest_ts", "processed_ts",
                          "latency_ms", "batch_id", "model")
                  .cache())
        n = scored.count()
        if n:
            scored.write.mode("append").parquet(out_dir)
            if a.kafka_out:
                (scored.select(F.col("id").alias("key"),
                               F.to_json(F.struct(*[c for c in scored.columns])).alias("value"))
                 .write.format("kafka").option("kafka.bootstrap.servers", a.bootstrap)
                 .option("topic", a.kafka_out).save())
        dur = time.time() - t0
        with open(os.path.join(metrics_dir, f"batch_{batch_id:06d}.json"), "w") as f:
            json.dump({"batch_id": batch_id, "rows": n, "seconds": round(dur, 3),
                       "finished_at": time.time()}, f)
        if n:
            print(f"[stream] batch {batch_id}: {n} articles in {dur:.2f}s")
        scored.unpersist()

    q = (events.writeStream.foreachBatch(process)
         .option("checkpointLocation", ckpt)
         .trigger(processingTime=a.trigger)
         .start())
    q.awaitTermination()


if __name__ == "__main__":
    main()
