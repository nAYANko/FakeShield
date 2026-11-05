#!/usr/bin/env bash
# Live demo WITHOUT Kafka: producer writes JSON files, Spark streams the folder.
set -euo pipefail
cd "$(dirname "$0")"

# Spark 4 requires Java 17/21. Homebrew's JDK is not registered with
# /usr/libexec/java_home, so point at it explicitly unless JAVA_HOME is already set.
export JAVA_HOME="${JAVA_HOME:-/opt/homebrew/opt/openjdk@17}"
# Bind Spark's driver to loopback (this host's name is not resolvable).
export SPARK_LOCAL_IP="${SPARK_LOCAL_IP:-127.0.0.1}"
# Use the project virtualenv rather than whatever `python` happens to be on PATH.
PY="${PY:-$PWD/.venv/bin/python}"
rm -rf streaming/inbox
"$PY" src/05_stream_classifier.py --source file --reset & SPARK_PID=$!
sleep 15
"$PY" src/04_producer.py --mode replay --sink file --rate 10 --limit 3000 & PROD_PID=$!
trap 'kill $SPARK_PID $PROD_PID 2>/dev/null' EXIT
"$PY" -m streamlit run dashboard/app.py
