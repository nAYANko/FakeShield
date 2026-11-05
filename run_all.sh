#!/usr/bin/env bash
# Offline part of the project: clean -> train -> embeddings -> figures.
set -euo pipefail
cd "$(dirname "$0")"

# Spark 4 requires Java 17/21. Homebrew's JDK is not registered with
# /usr/libexec/java_home, so point at it explicitly unless JAVA_HOME is already set.
export JAVA_HOME="${JAVA_HOME:-/opt/homebrew/opt/openjdk@17}"
# Bind Spark's driver to loopback (this host's name is not resolvable).
export SPARK_LOCAL_IP="${SPARK_LOCAL_IP:-127.0.0.1}"
# Use the project virtualenv rather than whatever `python` happens to be on PATH.
PY="${PY:-$PWD/.venv/bin/python}"
"$PY" src/01_clean_data.py
"$PY" src/02_train_baselines.py
"$PY" src/03_embeddings_word2vec.py
"$PY" src/06_make_figures.py
echo "Done. Results: reports/metrics.json, figures: reports/figures/"
