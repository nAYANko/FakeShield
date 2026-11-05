# FakeShield — Final Review Runbook (6 November 2026)

Scope is frozen. No new features, dependencies, models, datasets or benchmarks.
Everything below uses the code, models and reports already on disk.

Every number in this document is quoted from a file in `reports/`. Nothing is
estimated or predicted.

---

## 0. Current state

Nothing is running. Spark is capped at `local[2]` (`src/common.py`).

| Asset | State |
|---|---|
| `data/processed/` | ISOT 38,342 rows + McIntire 6,197 rows |
| `models/` | 5 fitted pipelines: naive_bayes, logistic_regression, random_forest, logistic_regression_combined, word2vec_lr |
| `reports/metrics.json` | offline results for all 4 evaluated models |
| `reports/streaming_test.json` | the verified 1,000-article live run |
| `streaming/predictions/` | 135 parquet files (1.6 MB) from that run |
| `reports/figures/` | 6 analysis charts + 4 old screenshots + 4 new (`*_nov5.jpg`, `dashboard_rss_live_nov6.jpg`) |
| `reports/rss_live_test.json` | the verified live RSS run (45 Guardian articles, 6 Nov) |

**The split is clean.** Verified directly from the parquet: 0 articles appear in
more than one split, 0 exact duplicates, 0 texts with conflicting labels, 0 texts
shared between ISOT and McIntire. Split sizes 26,867 / 5,670 / 5,805 match
`metrics.json` exactly.

---

## 1. Exact demo commands

### Before you touch anything — protect the verified run

`--reset` **deletes** `streaming/predictions` and `streaming/batch_metrics`, which
currently hold the run that `reports/streaming_test.json` describes. Back it up
first (this backup survives `--reset`):

```bash
cd /Users/krishuppal/Downloads/FakeNewsDetection
mkdir -p streaming/_verified_run_backup && cp -R streaming/predictions streaming/batch_metrics streaming/_verified_run_backup/
```

To restore it afterwards:

```bash
cd /Users/krishuppal/Downloads/FakeNewsDetection && rm -rf streaming/predictions streaming/batch_metrics && cp -R streaming/_verified_run_backup/predictions streaming/_verified_run_backup/batch_metrics streaming/
```

### Rehearsed end to end — 6 November 2026

The full sequence below was run start to finish and took **about two minutes**:

| Step | Measured |
|---|---|
| Terminal 1 — Kafka broker up | 3 s |
| Terminal 2 — Spark stream loaded model | 20 s |
| Terminal 3 — 200 articles replayed | 21 s (all scored 8 s later) |
| Terminal 4 — dashboard serving | 2 s |
| Terminal 5 — Guardian feed fetched and sent | 1 s (45 scored within 9 s) |

Result: 1,245 rows, 1,245 unique ids, live accuracy 76.6%, ISOT 97.1%, McIntire 57.1%,
micro-batches 0.52–0.66 s for 18–20 articles. Screenshot:
`reports/figures/dashboard_rehearsal_nov6.jpg`.

Note: RSS latency measured **2,128 ms** when run straight after the replay (backlog
still clearing), versus 1,301 ms standalone. Quote ~2 s if you run them back to back.

### Terminal 1 — Kafka broker

```bash
/opt/homebrew/opt/kafka/bin/kafka-server-start /opt/homebrew/etc/kafka/server.properties
```

Wait for `Kafka Server started`. Then in any terminal, confirm the two topics
(they persist on disk from the earlier run, so this should list both immediately):

```bash
/opt/homebrew/opt/kafka/bin/kafka-topics --bootstrap-server localhost:9092 --list
```

If either topic is missing, recreate (safe to re-run):

```bash
for t in news-stream news-predictions; do /opt/homebrew/opt/kafka/bin/kafka-topics --bootstrap-server localhost:9092 --create --if-not-exists --topic $t --partitions 3 --replication-factor 1; done
```

### Terminal 2 — Spark Structured Streaming classifier

```bash
cd /Users/krishuppal/Downloads/FakeNewsDetection && JAVA_HOME=/opt/homebrew/opt/openjdk@17 .venv/bin/python src/05_stream_classifier.py --source kafka --kafka-out news-predictions --reset
```

**Wait for the first micro-batch before starting the producer.** The job reads
`startingOffsets: latest`, so anything produced before it subscribes is skipped.
Readiness check, in another terminal:

```bash
ls /Users/krishuppal/Downloads/FakeNewsDetection/streaming/batch_metrics/batch_000000.json
```

### Terminal 3 — small replay of held-out articles

200 articles at 10/s ≈ 20 seconds:

```bash
cd /Users/krishuppal/Downloads/FakeNewsDetection && .venv/bin/python src/04_producer.py --mode replay --rate 10 --limit 200
```

### Terminal 4 — dashboard

**Use an explicit port.** Do not rely on the default 8501.

```bash
cd /Users/krishuppal/Downloads/FakeNewsDetection && .venv/bin/python -m streamlit run dashboard/app.py --server.port 8510
```

Open <http://localhost:8510>. **Maximise the window.** Below roughly 1280 px the
Offline tab's tables render collapsed to a single column — that is a browser-width
effect, not a data problem (verified: collapsed at 800 px, correct at 1280 px).

> **Why the explicit port — verified 6 Nov, this bit us in rehearsal.**
> Another Streamlit app on this machine (a separate experiment under
> `~/Documents/Codex/.../outputs/fakeshield`) was holding port **8501**. It serves a
> dashboard with the *same title and layout* but different data — "BERT embeddings +
> logistic regression", 219 articles, 93.5% accuracy. Opening `localhost:8501` showed
> that app instead of ours, with no error of any kind.
>
> **Check the subtitle before you present.** Ours reads
> **"Kafka → Spark Structured Streaming → Spark MLlib (TF-IDF) → Streamlit"**.
> If it says *BERT embeddings*, you are on the wrong dashboard.
>
> Safest: quit that other Streamlit before the review. `lsof -nP -iTCP:8501 -sTCP:LISTEN`
> shows what holds the port.

### Terminal 5 — live RSS finale (optional, but it is your best moment)

Stop the replay producer first (Ctrl-C in Terminal 3), then:

```bash
cd /Users/krishuppal/Downloads/FakeNewsDetection && .venv/bin/python -u src/04_producer.py --mode rss --interval 3600 --feeds "https://www.theguardian.com/world/rss"
```

It polls once, sends every new item, then sleeps — Ctrl-C once the dashboard updates.

**Verified 6 November 2026** (`reports/rss_live_test.json`): 45 items sent, **45
classified, 0 dropped by the 20-word filter**, 37 REAL / 8 FAKE, P(fake) median 0.13,
median latency **1,301 ms**.

Three things to know before you run it:

- **Use the Guardian feed.** Its summaries run ~117 words; BBC, NYT, NPR and Al Jazeera
  average 27–42. Training articles have a median of **382** words, so short blurbs sit
  in the bottom 3% of the length distribution the model was fitted on. All five default
  feeds were reachable and 151 of 153 items passed the filter, but Guardian is much the
  closest to the training distribution.
- **Live accuracy does not move.** RSS items carry `true_label = null`, and the
  dashboard filters to labelled rows before computing accuracy (`dashboard/app.py:71`).
  Verified with 45 RSS items mixed in: live accuracy stayed **76.8%**, ISOT **96.9%**,
  McIntire **57.6%**. The articles-processed counter and the fake/real split *do*
  include them — say that out loud rather than letting someone spot it.
- **Run it after the replay, not instead of it.** The replay is what produces a live
  accuracy figure; RSS is what proves the phrase "real-time" in your title.
- **Read the flagged list before you characterise it.** Which items get flagged changes
  with the feed, so the 6 November examples will not be the ones on screen. Glance at
  the titles first. If they are the usual crime/celebrity/sensational mix, say so. If
  one genuinely looks dubious, say *"that one is worth checking"* — do not assert that
  a headline you have not read is true.

### Afterwards — regenerate the streaming summary (optional)

```bash
cd /Users/krishuppal/Downloads/FakeNewsDetection && .venv/bin/python src/07_stream_report.py
```

Note this **overwrites** `reports/streaming_test.json` with the small run's numbers.
If you want the 1,000-article figures on the slides, restore the backup first and
do not run this.

### A note on `run_demo_kafka.sh`

It exists and is patched for this machine, but it replays `--limit 3000 --rate 5`
(≈10 minutes) and I have **not** executed it end to end. The five manual commands
above were run end to end on 6 November and timed. Use the manual sequence for the panel.

Also note: both `run_demo_kafka.sh` (line 25) and `run_demo_nokafka.sh` (line 18) start
Streamlit on the **default port**, so they are exposed to the 8501 collision described
under Terminal 4. I have not changed those scripts — the manual Terminal 4 command with
`--server.port 8510` is the one that was rehearsed.

---

## 2. What each component does

```
data/raw/*.csv
      │  src/01_clean_data.py          Spark: strip leakage, dedupe, deterministic 70/15/15 split
      ▼
data/processed/*.parquet
      │  src/02_train_baselines.py     Spark MLlib: TF-IDF → NB / LR / RF, tuned on validation
      │  src/03_embeddings_word2vec.py Spark MLlib: Word2Vec → LR
      ▼
models/<name>/                        saved PipelineModel (features + classifier together)
      │
      ├──────────────── offline ──────────────► reports/metrics.json ──► reports/figures/*.png
      │
      │  src/04_producer.py            --mode replay: held-out articles (labelled)
      │                                --mode rss:    live news feeds (unlabelled)
      ▼
Kafka topic `news-stream` (3 partitions)
      │  src/05_stream_classifier.py   Structured Streaming, 2-second micro-batches
      │                                same clean_text_col() as training, then the saved model
      ▼
   ┌──┴──────────────────────────┐
   ▼                             ▼
streaming/predictions/*.parquet   Kafka topic `news-predictions`
   │
   ▼  dashboard/app.py
Streamlit dashboard (Live tab + Offline tab)
```

| Component | Purpose |
|---|---|
| `src/common.py` | Spark session config **and the single text-cleaning function**. Training and streaming both call it, so a live article is normalised exactly like a training article — no train/serve skew. |
| `01_clean_data.py` | Loads ISOT + McIntire, strips publisher fingerprints, drops articles under 20 words, de-duplicates, assigns a deterministic split by hashing the article text. |
| `02_train_baselines.py` | Fits TF-IDF + Naive Bayes / Logistic Regression / Random Forest. Hyper-parameters chosen on validation, test scored once. Also runs the leakage ablation and the cross-dataset matrix. |
| `03_embeddings_word2vec.py` | Dense 150-d Word2Vec embeddings, mean-pooled, then LR. |
| `04_producer.py` | Publishes articles to Kafka as JSON. `--mode replay` sends held-out articles carrying their true label, so live accuracy can be measured. `--mode rss` polls real news feeds; those items have no label, so they are counted but excluded from accuracy. |
| `05_stream_classifier.py` | Reads Kafka, cleans, applies the saved `PipelineModel`, writes Parquet + a Kafka topic, logs per-batch timing. |
| `dashboard/app.py` | Live tab reads the Parquet sink; Offline tab reads `reports/metrics.json`. |

**Data flow in one sentence:** an article is published to Kafka, Spark picks it up
in a 2-second micro-batch, cleans it with the same function used in training,
scores it with the saved MLlib pipeline to get P(fake), and writes the result to
Parquet and a Kafka topic, which the dashboard reads.

---

## 3. Five-minute demo script

**0:00 — Problem (30s).** Millions of articles a day; detection has to happen at
publication time, at scale. So this is both an NLP problem and a Big Data problem.

**0:30 — Architecture (45s).** Show the diagram. Six PySpark scripts. Emphasise one
design decision: *the streaming job reuses the exact cleaning function and the exact
saved pipeline from training.*

**1:15 — The finding that shaped the project (60s).** Open `reports/figures/leakage_ablation.png`.
99.2% of ISOT's real articles contain `(Reuters)`; 0.04% of fake ones do. A one-line
rule "contains (Reuters) → real" scores **99.52%** on ISOT — better than every model
we trained — and **49.86%** on an unseen dataset. That rule is not detecting fake news;
it is detecting Reuters. So we strip those artefacts before training. This is the
strongest point in the project; spend the time here.

**2:15 — Live demo, replay (60s).** Terminals already running. Start the producer
(`--limit 200`). Switch to the dashboard. Point at: articles climbing, P(fake)
histogram separating into two modes, the per-source accuracy bars, the live feed with
`truth` beside `label`.

**3:15 — Live news finale (60s).** Ctrl-C the replay producer, run the RSS command
(Terminal 5). Within ~15 seconds the feed fills with **today's Guardian headlines**,
`truth` reading `unknown`. Then read out the ones it flagged — on 6 November those were
the Russell Brand verdict, the "We will kill Trump" banner, and a dinosaur-fossil story
— and deliver the line: *"None of these are false. They are crime, celebrity and
sensational science. The model learned Reuters house style as the signature of truth.
This is the 97.6%-to-57.3% generalisation gap, happening live, on articles published
today."* That is the strongest 15 seconds available to you.

**4:15 — Results (30s).** Offline tab. Logistic Regression **0.9764** on the ISOT test
split, **0.5732** on McIntire. Say the quiet part out loud: *in-domain accuracy does
not transfer.* Then the fix we measured — training on both sources lifts unseen-source
accuracy to **0.8231** while ISOT stays at **0.9686**. Data diversity beat model choice.

**4:45 — Honest limits (15s).** SparkNLP lemmatisation was attempted and interrupted
without results; the BERT benchmark was not run; multi-node scaling is unmeasured.
Everything claimed is in `reports/`.

---

## 4. Twelve likely panel questions

**1. Your dashboard says 76.8% live accuracy but your slide says 96.9%. Which is it?**
Both, and they measure different things. 76.8% is the pooled figure over all 1,000
replayed articles, which are a mix of two datasets. Split by source: 96.93% on the 488
ISOT test articles, 57.62% on the 512 McIntire articles. The pooled number is just the
weighted average of a strong in-domain result and a weak cross-domain one.

**2. Why only 97.6%? Isn't this a solved problem?**
97.64% is in-domain, on ISOT's own held-out split. The same model gets 57.32% on
McIntire. The honest claim is that we classify *ISOT-style* articles well, not that we
detect fake news in general.

**3. What is the leakage you found?**
ISOT's real articles come from Reuters and 99.21% of them contain the `(Reuters)`
dateline, against 0.04% of fake ones. The `subject` column is also completely disjoint
between the classes. A model trained on raw text learns the publisher, not deception.

**4. How do you know the leak mattered?**
We measured it three ways. A one-line rule "contains (Reuters) → real" gets 0.9952 on
ISOT and 0.4986 on McIntire — worse than a coin flip. LR on uncleaned text: 0.9857 ISOT
/ 0.5954 McIntire. LR on cleaned text: 0.9764 / 0.5732. Cleaning costs about a point
in-domain and removes a shortcut that does not generalise.

**5. Why Logistic Regression and not a transformer?**
LR was the best in-domain model we measured (0.9764, F1 0.9741, AUC 0.996) and the
cheapest to serve, so it is the one deployed in the stream. We did measure a dense
alternative: Word2Vec + LR is slightly worse in-domain (0.9635) but transfers better
(F1 0.6975 vs 0.6519 on McIntire). The BERT comparison is scripted but **not run**.

**6. Is this genuinely real-time?**
On the measured 1,000-article run: median end-to-end latency 1,141.6 ms, 95th
percentile 2,055 ms, and Spark spent a mean of 0.573 s per micro-batch across 45
batches. Most of the latency is the 2-second trigger interval, not the model.

**7. How do you know nothing was lost or duplicated?**
The producer sent 1,000 events; `news-stream` held 1,000 across its 3 partitions,
`news-predictions` held 1,000, and the Parquet sink has 1,000 rows with 1,000 distinct
ids. In and out match exactly.

**8. How do you know your test set is really held out?**
The split is a deterministic hash of the article text, so an article lands in the same
split on every run. We verified from the saved data that no article appears in more than
one split, there are no exact duplicates, and no text is shared between ISOT and
McIntire. Earlier the split used a per-partition random seed, which was not stable
across runs — we found that and fixed it.

**9. Does it scale? Have you run a cluster?**
No. Everything was run in Spark local mode; multi-node scaling is **unmeasured**. The
code is ordinary Spark, so the master URL is the only change needed, but we are not
claiming a scaling result we have not measured.

**10. What is the biggest limitation?**
Generalisation, not engineering. Even after cleaning, the most predictive terms are
house style — `said`, `wednesday`, `thursday` for Reuters; `video`, `via`, `breaking`
for the fake-news blogs. The pipeline works end to end; the model is still partly an
outlet-style classifier. The measured fix is more diverse training data, which took
unseen-source accuracy from 0.6039 to 0.8231.

**11. Are those really live articles, and do you know the correct answers for them?**
They are pulled live from the Guardian World feed at demo time — nothing is cached or
pre-selected. And no, they carry no ground-truth labels, which is exactly why the
dashboard shows `unknown` in the truth column and excludes them from live accuracy. We
never compute an accuracy figure on unlabelled data. Every accuracy number we quote
comes from held-out articles whose labels we know.

**12. Your model just flagged genuine Guardian articles as fake. Hasn't it failed?**
It has told us precisely what it learned. In the 6 November run it called 37 of 45 real;
the 8 it flagged were crime, celebrity and sensational-science stories, and none of them
are false. The model keys on register, not veracity — Reuters wire style reads as "real"
to it. That is the same effect as the 97.6% → 57.3% drop on unseen data, and it is why
we measured mixed-source training as the fix rather than reaching for a bigger model.

---

## 5. Essential slide corrections

All replacements below come from `reports/metrics.json`, `reports/streaming_test.json`
and `reports/cleaning_report.json` as they stand now. The previous deck numbers are
preserved in `reports/metrics_original_deck.json` and
`reports/streaming_test_original_deck.json`.

### Unchanged — do not edit
Slide 19 in full (99.2% / 0.04% / 5,879 duplicates / 44,898 → 38,342), McIntire 6,197,
and "1,000 articles classified live".

### Must change

| Slide | Currently says | Should say |
|---|---|---|
| 1 | October 2026 | November 2026 |
| 4 (obj 05) | LR 97.3%, F1 0.971; 58.0% unseen | LR **97.6%**, F1 **0.974**; **57.3%** unseen |
| 4 (obj 03) | "SparkNLP lemma + BERT scripted, not yet benchmarked" | "lemma attempted, **interrupted with no results**; BERT **not run**" |
| 5 (item 05) | mixed training recovers 79% | recovers **82.3%** |
| 7 | "Git & GitHub — IN USE" | **No git repository exists** in the project folder. Remove the claim or run `git init` and commit. |
| 8 / 22 | median 1.8 s, 95th 3.5 s, 0.64 s/batch, 25 rows/batch, 40 batches | **1.14 s**, **2.06 s**, **0.573 s**, **22.2 rows**, **45 batches** |
| 8 | "~5,900 articles/s on 2 CPU cores" | See the throughput note below |
| 13 | old screenshot | optionally `reports/figures/dashboard_live_nov5.jpg` (1,000 articles, 76.8%, 1,142 ms) |
| 14 | 97.3% in-domain vs 58.0% unseen; W2V F1 0.696 vs 0.656 | **97.6%** vs **57.3%**; W2V F1 **0.698** vs **0.652** |
| 15 | "97% → 57%; mixed training 79%" | "**97.6% → 57.3%**; mixed training **82.3%**" |
| 16 (item 03) | "Live News Sources — RSS implemented, not yet run as a service" | **Demonstrated 6 Nov**: 45 live Guardian articles classified end to end. Mark **DEMONSTRATED**, not "code ready" (`reports/rss_live_test.json`). |
| 17 | "Best in-domain: LR 97.3%, F1 0.971" | LR **97.6%**, F1 **0.974** |
| 17 | REMAINING: "Kafka Broker Demo — with Kafka on Docker" | **Done**, against a local Kafka 4.4.0 (KRaft) broker, not Docker. 1,000 messages in and 1,000 out. |
| 17 | REMAINING: SparkNLP BERT | keep as remaining — **not run** |
| 17 | REMAINING: Cluster Run | keep — **unmeasured** |
| 20 | model table + "5,677 articles" | table below; test split is **5,805** |
| 21 | matrix + "1,181 hold-out" | matrix below; hold-out is **1,227** |

### Slide 20 — replacement table (ISOT test split, 5,805 articles)

| Model | Acc. | Prec. | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Naive Bayes | 0.9321 | 0.9087 | 0.9475 | 0.9277 | 0.957 |
| Logistic Regression | 0.9764 | 0.9814 | 0.9670 | 0.9741 | 0.996 |
| Random Forest | 0.9547 | 0.9812 | 0.9190 | 0.9491 | 0.994 |
| Word2Vec + LR | 0.9635 | 0.9669 | 0.9531 | 0.9600 | 0.9936 |

### Slide 21 — replacement matrix (accuracy)

| | Test: ISOT | Test: McIntire |
|---|---|---|
| Train: ISOT | 0.9764 | 0.6039 |
| Train: McIntire | 0.6382 | 0.9177 |
| Train: ISOT + McIntire | 0.9686 | 0.8231 |

Top terms, using only terms present in the **current** run (the deck's `rncincle`,
`rinos`, `humbled`, `revving`, `nino`, `strode`, `luckiest` are no longer in the top 25):

- Top FAKE: `video`, `via`, `breaking`, `nyp`, `bam`
- Top REAL: `said`, `wednesday`, `thursday`, `tuesday`, `briton`

The argument is unchanged and now better supported: weekday names plus `said` are
Reuters house style; `via`, `video`, `breaking` are blog style.

### The throughput column — read this before editing slide 8 or 20

Two measured figures exist, from different machines and core counts:

- **5,911 art/s** for LR — the original run, labelled "2 cores", in `reports/metrics_original_deck.json`.
- **31,005 art/s** for LR — the current run on this laptop using all cores, in `reports/metrics.json`.

They are not comparable, and Spark is now capped at 2 cores, so neither describes what
a re-run today would produce. **Safest: delete the Art/s column**, or keep exactly one
figure and label its machine and core count. Do not present a number you have not
re-measured.

---

## 6. Fallback if the live demo fails

Everything needed to present without running anything:

- `reports/figures/dashboard_live_nov5.jpg` — live dashboard, 1,000 articles
- `reports/figures/dashboard_offline_nov5.jpg` — offline results table
- `reports/figures/dashboard_offline_matrices_nov5.jpg` — confusion matrices
- `reports/figures/leakage_ablation.png`, `model_comparison.png`, `cross_dataset.png`, `lr_top_terms.png`, `confusion_matrices.png`, `eda_length.png`
- `reports/figures/dashboard_rss_live_nov6.jpg` — live Guardian headlines classified
- `reports/figures/dashboard_rehearsal_nov6.jpg` — full rehearsal, 1,245 articles
- `reports/streaming_test.json` — the full 1,000-article run
- `reports/rss_live_test.json` — the verified 45-article live RSS run

If Spark fails to start, the cause on this machine is almost always `JAVA_HOME`. There
is no Java on `PATH` and `/usr/libexec/java_home` cannot see the Homebrew JDK, so every
Spark command must carry `JAVA_HOME=/opt/homebrew/opt/openjdk@17`.
