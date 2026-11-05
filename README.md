# FakeShield: Real-Time Fake News Detection with Distributed NLP & Streaming Analytics

Minor Specialization Project, Big Data Analytics, MIT Manipal
Team: Ayan Singh · Krish Uppal · Anushka Thakur · Smeet Pancholi. Guide: Ms. Athira Gopalakrishnan

```
 News source ──► Apache Kafka ──► Spark Structured Streaming ──► cleaning + TF-IDF ──► MLlib classifier ──► Parquet / Kafka ──► Streamlit
 (RSS / replay)   news-stream       2 s micro-batches             (same code as training)   P(fake)            sinks              dashboard
```

## Results (measured; all numbers are in `reports/metrics.json`)

| Model (Spark MLlib) | ISOT test acc. | ISOT F1 | ROC-AUC | McIntire (unseen) acc. | McIntire F1 | Scoring speed* |
|---|---|---|---|---|---|---|
| TF-IDF + Naive Bayes | 0.930 | 0.924 | 0.957 | 0.554 | 0.642 | 4,083 art/s |
| **TF-IDF + Logistic Regression** | **0.973** | **0.971** | **0.994** | 0.580 | 0.656 | **5,911 art/s** |
| TF-IDF + Random Forest | 0.957 | 0.952 | 0.994 | 0.573 | 0.624 | 2,555 art/s |
| Word2Vec + Logistic Regression | 0.960 | 0.956 | 0.992 | **0.634** | **0.696** | 5,115 art/s |

\*Local mode, 2 CPU cores; throughput varies about ±20% between runs (a rerun gave 4,774 art/s for LR), while all quality metrics reproduced exactly. FAKE is the positive class. Test split = 5,677 articles; McIntire = 6,197 articles from different outlets, never used in training.

**Key findings**
1. **ISOT leaks its label.** 99.2% of real articles contain `(Reuters)` (vs 0.04% of fake ones), and the `subject` column is disjoint between the two classes. A one-line rule, "contains (Reuters) → real", scores **99.4%** on ISOT, better than every model, and 49.9% on McIntire. The cleaning job strips these artefacts.
2. **In-domain accuracy does not transfer.** Trained on ISOT, every model drops to 55–63% on McIntire. Trained on McIntire, LR scores 63.5% on ISOT.
3. **Data diversity helps more than model choice.** Training on ISOT + McIntire raises McIntire hold-out accuracy from 57.3% to **79.2%**, while ISOT stays at 96.6%.
4. **Streaming works end to end.** 1,000 replayed articles were classified with none lost or duplicated. Median latency from send to prediction was 1.8 s (95th percentile 3.5 s), mostly the 2 s trigger interval. Spark spent 0.64 s per micro-batch. Live accuracy was 97.7% on ISOT articles and 58.0% on McIntire ones, matching the offline numbers.

Figures are in `reports/figures/`.

## Project layout

```
src/common.py                 Spark session + the shared text-cleaning function (used by training AND streaming)
src/01_clean_data.py          Spark: load, strip leakage, dedupe, 70/15/15 split -> data/processed/*.parquet
src/02_train_baselines.py     Spark MLlib: TF-IDF + NB / LR / RF, tuning, leakage ablation, cross-dataset tests
src/03_embeddings_word2vec.py Spark MLlib Word2Vec + LR (dense embeddings)
src/03_sparknlp_pipeline.py   SparkNLP: lemmatiser pipeline and BERT sentence embeddings (needs internet on 1st run)
src/04_producer.py            Kafka (or file) producer: replay held-out articles, or poll RSS feeds
src/05_stream_classifier.py   Spark Structured Streaming classifier (Kafka or file source)
src/06_make_figures.py        Report figures
src/07_stream_report.py       Summarise a streaming run -> reports/streaming_test.json
dashboard/app.py              Streamlit dashboard (live tab + offline evaluation tab)
docker-compose.yml            Single-node Kafka (KRaft) + topic creation
run_all.sh                    Offline pipeline end to end
run_demo_kafka.sh             Live demo with Kafka (Docker)
run_demo_nokafka.sh           Live demo without Kafka (file source)
```

## Setup

Requirements: **Python 3.10–3.12**, **Java 17 or 21** (Spark 4 needs Java 17+), about 6 GB RAM, and Docker for the Kafka demo.

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash scripts/download_data.sh                              # or copy Fake.csv/True.csv into data/raw/isot/
```

> **Windows:** Spark on Windows also needs `winutils.exe` and `HADOOP_HOME` set. WSL2 (Ubuntu) avoids this, and is the easiest route.

## Run

**Offline pipeline** (about 30 min on a 2-core machine, much less on a laptop with 8 cores):
```bash
./run_all.sh            # clean -> train 3 baselines -> Word2Vec -> figures
```

The trained models in `models/` are included, but the replay producer reads `data/processed/`, so run at least `python src/01_clean_data.py` before a live demo.

**Live demo with Kafka:**
```bash
./run_demo_kafka.sh     # starts Kafka, the streaming job, a replay producer and the dashboard
# open http://localhost:8501
```
Or run each step by hand in separate terminals:
```bash
docker compose up -d
python src/05_stream_classifier.py --source kafka --kafka-out news-predictions --reset
python src/04_producer.py --mode replay --rate 5 --limit 3000      # or: --mode rss --interval 60
streamlit run dashboard/app.py
```

**Live demo without Kafka** (useful if Docker isn't available): `./run_demo_nokafka.sh`

**SparkNLP / BERT experiment** (downloads about 1 GB of jars and models on first run):
```bash
pip install spark-nlp==7.0.0
python src/03_sparknlp_pipeline.py --experiment lemma
python src/03_sparknlp_pipeline.py --experiment bert --sample 0.3      # 30% of train to fit in laptop RAM
python src/06_make_figures.py                                          # adds the new models to the charts
```

## Method notes

- **Labels:** 1 = FAKE, 0 = REAL. Splits are random with seed 42, made after de-duplication, so no text appears in two splits.
- **Cleaning (`common.py`):** title + body; strip Reuters datelines and tags, image credits, `pic.twitter.com` links, @handles and URLs; turn every apostrophe into a space (ISOT fake articles were scraped without apostrophes, so leaving them would leak the label); lower-case; letters only. Articles under 20 words are dropped, and so is any text that appears under both labels.
- **Tuning:** Naive Bayes smoothing {0.1, 0.5, 1}, LR regParam {0.001, 0.01, 0.1}, RF depth {10, 20} with 100 trees. Each is chosen by macro-F1 on the validation split, then the test split is scored once.
- **McIntire hygiene:** any McIntire article whose normalised title also appears in ISOT is removed (14 articles).
- **Streaming:** `foreachBatch` applies the saved `PipelineModel`, writes Parquet (for the dashboard) and optionally a Kafka topic, and logs per-batch timing. Checkpoints live in `streaming/checkpoints/`.

## Not done yet / limitations

- The SparkNLP BERT benchmark is scripted but has not been run.
- Everything ran in Spark local mode; multi-node scaling has not been measured.
- The Kafka source path is implemented but was tested here only with the file source, which uses the same processing function. Run `run_demo_kafka.sh` to verify it with a real broker.
- Even after cleaning, the most predictive LR terms include outlet-style markers ("said" and weekday names for Reuters; "via", "video", "breaking" for fake sites). The in-domain scores therefore partly measure source style.

## Data

- ISOT Fake and True News (University of Victoria), via the Kaggle release ("Fake and Real News Dataset").
- McIntire `fake_or_real_news.csv` (6,335 articles, 2016 US election period).
