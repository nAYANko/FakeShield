"""
Stage 1 - Distributed data cleaning (PySpark).

Input : data/raw/isot/{Fake,True}.csv, data/raw/mcintire/fake_or_real_news.csv
Output: data/processed/isot_clean.parquet      (train / val / test split column)
        data/processed/mcintire_clean.parquet  (independent cross-dataset test set)
        reports/cleaning_report.json

Steps
  1. Load both ISOT files, attach label (1 = fake, 0 = real), drop `subject`
     and `date` (both encode the label: subject values are disjoint per class,
     and real-news dates carry a trailing space).
  2. Build `clean_text` = title + body with publisher artefacts stripped and
     normalised (see common.py). Keep `leaky_text` (normalised, NOT stripped)
     only for the leakage ablation experiment.
  3. Drop empty / very short articles (< MIN_WORDS words).
  4. Exact de-duplication on clean_text; drop texts that occur under both labels.
  5. Deterministic 70/15/15 split by hash(clean_text, SEED) - stable across runs.
  6. Clean McIntire the same way and remove any article whose normalised title
     also appears in ISOT, so the external test set is truly unseen.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pyspark.sql import functions as F, Window  # noqa: E402
from common import (  # noqa: E402
    FAKE, REAL, MIN_WORDS, SEED, PROCESSED, RAW_ISOT, RAW_MCINTIRE, REPORTS,
    get_spark, read_news_csv, clean_text_col, normalise, word_count,
)


def main():
    spark = get_spark("FakeShield-01-clean")
    report = {}

    fake = read_news_csv(spark, os.path.join(RAW_ISOT, "Fake.csv")).withColumn("label", F.lit(FAKE))
    real = read_news_csv(spark, os.path.join(RAW_ISOT, "True.csv")).withColumn("label", F.lit(REAL))
    raw = fake.unionByName(real).select("title", "text", "subject", "label")
    report["raw_rows"] = {"fake": fake.count(), "real": real.count()}

    # Evidence for the leakage findings (computed before anything is dropped)
    leak = raw.groupBy("label").agg(
        F.count("*").alias("n"),
        F.avg(F.col("text").rlike(r"\(Reuters\)").cast("int")).alias("share_with_reuters_tag"),
        F.countDistinct("subject").alias("distinct_subjects"),
        F.collect_set("subject").alias("subjects"),
    ).collect()
    report["leakage_evidence"] = {
        ("fake" if r["label"] == FAKE else "real"): {
            "share_with_reuters_tag": round(r["share_with_reuters_tag"], 4),
            "subjects": sorted(r["subjects"]),
        } for r in leak
    }

    df = (
        raw.withColumn("clean_text", clean_text_col(F.col("title"), F.col("text"), strip_leaks=True))
           .withColumn("leaky_text", clean_text_col(F.col("title"), F.col("text"), strip_leaks=False))
           .withColumn("title_norm", normalise(F.coalesce(F.col("title"), F.lit(""))))
           .withColumn("n_words", word_count(F.col("clean_text")))
           .drop("subject")
    )

    n0 = df.count()
    df = df.filter(F.col("n_words") >= MIN_WORDS)
    n_short = n0 - df.count()

    # Texts that appear under both labels are unusable
    conflict = df.groupBy("clean_text").agg(F.countDistinct("label").alias("k")).filter("k > 1")
    n_conflict_texts = conflict.count()
    df = df.join(conflict.select("clean_text"), "clean_text", "left_anti")

    n1 = df.count()
    df = df.dropDuplicates(["clean_text"])
    n_dupes = n1 - df.count()

    # Deterministic, content-based split.
    # F.rand(SEED) is seeded per *partition*, so the split assignment changed whenever
    # upstream shuffling changed. Regenerating the data after the models were fitted
    # therefore moved articles between train and test, silently leaking the training
    # set into the "test" split (measured: test accuracy 0.9931 vs a true held-out
    # 0.9734). Hashing clean_text gives the same bucket for the same article on every
    # run, under any partitioning.
    df = df.withColumn("_bucket", F.pmod(F.hash(F.col("clean_text"), F.lit(SEED)), F.lit(100))).withColumn(
        "split",
        F.when(F.col("_bucket") < 70, "train").when(F.col("_bucket") < 85, "val").otherwise("test"),
    ).drop("_bucket").withColumn("id", F.monotonically_increasing_id())
    df = df.repartition(8).cache()

    out = os.path.join(PROCESSED, "isot_clean.parquet")
    df.select("id", "title", "text", "clean_text", "leaky_text", "title_norm", "n_words", "label", "split") \
      .write.mode("overwrite").parquet(out)

    report["isot_cleaning"] = {
        "removed_short_or_empty": n_short,
        "conflicting_texts_removed": n_conflict_texts,
        "exact_duplicates_removed": n_dupes,
        "final_rows": df.count(),
        "by_split_and_label": {
            f"{r['split']}_{'fake' if r['label'] == FAKE else 'real'}": r["count"]
            for r in df.groupBy("split", "label").count().collect()
        },
    }

    # ---------------- McIntire (independent test set) ----------------
    mc = read_news_csv(spark, os.path.join(RAW_MCINTIRE, "fake_or_real_news.csv")) \
        .filter(F.col("label").isin("FAKE", "REAL")) \
        .withColumn("label", F.when(F.col("label") == "FAKE", F.lit(FAKE)).otherwise(F.lit(REAL)))
    mc_raw_n = mc.count()
    mc = (
        mc.withColumn("clean_text", clean_text_col(F.col("title"), F.col("text"), True))
          .withColumn("leaky_text", clean_text_col(F.col("title"), F.col("text"), False))
          .withColumn("title_norm", normalise(F.coalesce(F.col("title"), F.lit(""))))
          .withColumn("n_words", word_count(F.col("clean_text")))
          .filter(F.col("n_words") >= MIN_WORDS)
          .dropDuplicates(["clean_text"])
    )
    mc_after_basic = mc.count()
    isot_titles = df.select("title_norm").filter(F.length("title_norm") > 15).distinct()
    mc = mc.join(isot_titles, "title_norm", "left_anti")
    mc_final = mc.count()
    mc.select("title", "text", "clean_text", "leaky_text", "n_words", "label") \
      .write.mode("overwrite").parquet(os.path.join(PROCESSED, "mcintire_clean.parquet"))
    report["mcintire_cleaning"] = {
        "raw_rows": mc_raw_n,
        "after_short_and_dedup": mc_after_basic,
        "removed_overlap_with_isot_titles": mc_after_basic - mc_final,
        "final_rows": mc_final,
        "by_label": {("fake" if r["label"] == FAKE else "real"): r["count"]
                     for r in mc.groupBy("label").count().collect()},
    }

    os.makedirs(REPORTS, exist_ok=True)
    with open(os.path.join(REPORTS, "cleaning_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
