"""
Shared configuration and text-cleaning logic.

The SAME `clean_text_col` function is used by the batch cleaning job, the
training job and the streaming classifier, so a live article is normalised
exactly like a training article (no train/serve skew).
"""
import os
from pyspark.sql import SparkSession, Column
from pyspark.sql import functions as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_ISOT = os.path.join(ROOT, "data", "raw", "isot")
RAW_MCINTIRE = os.path.join(ROOT, "data", "raw", "mcintire")
PROCESSED = os.path.join(ROOT, "data", "processed")
MODELS = os.path.join(ROOT, "models")
REPORTS = os.path.join(ROOT, "reports")
FIGURES = os.path.join(REPORTS, "figures")
STREAM_DIR = os.path.join(ROOT, "streaming")

# Label convention used everywhere: 1 = FAKE, 0 = REAL
FAKE, REAL = 1, 0
SEED = 42
MIN_WORDS = 20


def get_spark(app_name: str, extra_conf: dict | None = None) -> SparkSession:
    # Capped at 2 local cores by default to keep this laptop cool; every value below is
    # still overridable by environment variable (e.g. SPARK_MASTER="local[*]" to use all
    # cores again, or a cluster URL), so nothing here limits a real deployment.
    master = os.environ.get("SPARK_MASTER", "local[2]")
    # In local mode, bind the driver to loopback. Spark otherwise resolves the machine's
    # hostname, which fails outright when that name is unresolvable or contains ':' (as
    # some default macOS names do) with java.nio.channels.UnresolvedAddressException.
    # An explicitly exported SPARK_LOCAL_IP still wins, so cluster runs are unaffected.
    if master.startswith("local"):
        os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "4g"))
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "4"))
        .config("spark.default.parallelism", os.environ.get("SPARK_DEFAULT_PARALLELISM", "2"))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
    )
    for k, v in (extra_conf or {}).items():
        builder = builder.config(k, v)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def strip_source_artefacts(col: Column) -> Column:
    """Remove publisher fingerprints that leak the label in ISOT.

    * 99.2% of ISOT 'real' articles open with a dateline such as
      "WASHINGTON (Reuters) - ". Almost no fake article contains "(Reuters)".
    * Fake articles carry image credits ("Featured image via ..."),
      embedded tweets (pic.twitter.com / @handles) and raw URLs.
    A model that sees these learns *who published* the text, not whether it
    is deceptive, so they are removed before any feature extraction.
    """
    c = col
    # Leading dateline: up to ~120 chars ending in "(Reuters) -"
    c = F.regexp_replace(c, r"^.{0,120}?\(Reuters\)\s*[-–—]\s*", "")
    c = F.regexp_replace(c, r"(?i)\(?reuters\)?", " ")
    c = F.regexp_replace(c, r"(?i)(featured|header|top)?\s*image\s+(via|credit|courtesy)[^.\n]*", " ")
    c = F.regexp_replace(c, r"(?i)pic\.twitter\.com/\S+", " ")
    c = F.regexp_replace(c, r"(?i)https?://\S+|www\.\S+|\S+\.(com|org|net)/\S*", " ")
    c = F.regexp_replace(c, r"@\w+", " ")
    c = F.regexp_replace(c, r"(?i)\b(21st century wire|21wire)\b", " ")
    return c


def normalise(col: Column) -> Column:
    """Lower-case, unify apostrophes, drop non-letters, collapse whitespace.

    ISOT fake articles were scraped with apostrophes replaced by spaces
    ("couldn t") while real ones keep them ("couldn't"). Turning every
    apostrophe into a space removes that formatting tell as well.
    """
    c = F.lower(col)
    c = F.regexp_replace(c, r"[‘’'`´]", " ")
    c = F.regexp_replace(c, r"[^a-z\s]", " ")
    c = F.regexp_replace(c, r"\s+", " ")
    return F.trim(c)


def clean_text_col(title: Column, text: Column, strip_leaks: bool = True) -> Column:
    full = F.concat_ws(". ", F.coalesce(title, F.lit("")), F.coalesce(text, F.lit("")))
    if strip_leaks:
        full = strip_source_artefacts(full)
    return normalise(full)


def word_count(col: Column) -> Column:
    return F.when(F.length(col) == 0, 0).otherwise(F.size(F.split(col, " ")))


def read_news_csv(spark, path):
    return (
        spark.read.option("header", True)
        .option("multiLine", True)
        .option("escape", '"')
        .option("quote", '"')
        .csv(path)
    )
