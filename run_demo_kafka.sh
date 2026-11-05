#!/usr/bin/env bash
# Live demo WITH Kafka (needs Docker): Kafka -> Spark Structured Streaming -> Streamlit.
set -euo pipefail
cd "$(dirname "$0")"

# Spark 4 requires Java 17/21. Homebrew's JDK is not registered with
# /usr/libexec/java_home, so point at it explicitly unless JAVA_HOME is already set.
export JAVA_HOME="${JAVA_HOME:-/opt/homebrew/opt/openjdk@17}"
# Bind Spark's driver to loopback (this host's name is not resolvable).
export SPARK_LOCAL_IP="${SPARK_LOCAL_IP:-127.0.0.1}"
# Use the project virtualenv rather than whatever `python` happens to be on PATH.
PY="${PY:-$PWD/.venv/bin/python}"
# Kafka via Docker if available, otherwise expect a local broker (e.g. Homebrew).
if command -v docker >/dev/null 2>&1; then
  docker compose up -d
  echo "Waiting for Kafka..."; sleep 15
else
  echo "docker not found - expecting a Kafka broker on localhost:9092"
  echo "  start one with:  brew services start kafka"
fi
"$PY" src/05_stream_classifier.py --source kafka --kafka-out news-predictions --reset & SPARK_PID=$!
sleep 30   # first run downloads the spark-sql-kafka connector
"$PY" src/04_producer.py --mode replay --rate 5 --limit 3000 & PROD_PID=$!
trap 'kill $SPARK_PID $PROD_PID 2>/dev/null' EXIT
"$PY" -m streamlit run dashboard/app.py
