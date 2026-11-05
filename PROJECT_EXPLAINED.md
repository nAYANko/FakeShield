# FakeNewsDetection — What We Planned vs What Exists

Plain-language guide for the final review. Every number here was read out of
`reports/metrics.json`, `reports/cleaning_report.json` or `reports/streaming_test.json`
on 5 Nov 2026. Nothing is estimated.

---

## 1. The project in one paragraph

We built a system that reads news articles one at a time as they arrive, cleans the
text, turns it into numbers, runs a trained classifier over it, and shows the verdict
on a live dashboard within about a second. It is built out of Big Data tools (Kafka,
Spark, MLlib, Streamlit) rather than a single Python script, because the whole point
of the project is to show the *architecture* scales, not just that a classifier works.
The headline finding is uncomfortable and it is the most interesting thing we have:
the model scores **97.6% on the dataset it was trained on, but only 57.3% on a
different dataset**. That gap is the real research result.

---

## 2. Every component, what it is, and why it's here

### Apache Kafka — the conveyor belt
**What it is.** A message queue. One program (the *producer*) drops messages onto a
named list called a *topic*; another program (the *consumer*) picks them off. Kafka
keeps the messages on disk, so if the consumer crashes and restarts, it carries on
from where it stopped instead of losing everything.

**Why we need it.** Without Kafka, the news source and the classifier would have to
run at the same speed, in the same process. If the classifier slowed down, articles
would be dropped on the floor. Kafka decouples them: the producer can push 500
articles a second while the classifier chews through them at its own pace; the backlog
just sits in the topic. It also lets us split the work — our `news-stream` topic has
**3 partitions**, so three Spark workers could read from it in parallel.

**In our project.** `src/04_producer.py` reads held-out articles and pushes them to
the `news-stream` topic. The classifier reads from there and writes its verdicts back
to a second topic, `news-predictions`. We verified a full round-trip: 1,000 articles
in (340 + 305 + 355 across the three partitions), 1,000 out, none lost, none duplicated.

### Apache Spark — the engine
**What it is.** A distributed computing engine. You write code that looks like it runs
on one machine; Spark splits the data into chunks and runs the same code on every
chunk, on as many machines as you have.

**Why we need it.** This is the Big Data requirement of the project. Cleaning 44,898
articles on a laptop with pandas would work fine — but it would not work on 44 million.
Spark code written for a laptop runs on a 50-node cluster by changing one setting
(the *master URL*). We run in `local[2]` mode, meaning 2 CPU cores of this laptop
pretending to be a tiny cluster.

**In our project.** Every single stage is a Spark job: cleaning, training, evaluation,
and the live stream.

### Spark Structured Streaming — the "real-time" part
**What it is.** Spark's way of treating a never-ending stream as a table that keeps
growing. Every 2 seconds it grabs whatever new rows arrived, runs your code on just
those rows, and appends the output. Each of these little runs is a **micro-batch**.

**Why we need it.** This is what makes the project "real-time" rather than "batch". A
traditional system collects a day of articles and processes them overnight. Ours
classifies an article roughly a second after it is published. Structured Streaming also
writes **checkpoints** — a note on disk saying "I have processed up to here" — so if
the job dies mid-stream, it restarts without reprocessing or skipping.

**In our project.** `src/05_stream_classifier.py`. Measured: **45 micro-batches,
22.2 articles each on average, 0.573 seconds of Spark work per batch**.

### Spark MLlib — the machine learning library
**What it is.** Spark's built-in ML library. Its key idea is the **Pipeline**: you chain
together the steps (split text into words → remove stopwords → count words → weight
them → classify) into one object, `fit()` it once, and save it. When you load it back,
it does the *exact* same sequence of steps.

**Why that matters enormously.** It eliminates **train/serve skew** — the classic bug
where the live system preprocesses text slightly differently from training, so the
model silently gets worse. Because we save and reload the whole pipeline, a live
article goes through byte-identical processing to a test article. We also deliberately
share one cleaning function, `clean_text_col()` in `src/common.py`, between the
training script and the streaming script, for the same reason.

**In our project.** Four trained models saved in `models/`: Naive Bayes, Logistic
Regression, Random Forest, Word2Vec + LR — plus a fifth trained on both datasets
combined.

### TF-IDF — turning text into numbers
**What it is.** Two ideas stuck together. **TF** (term frequency) = how often a word
appears in this article. **IDF** (inverse document frequency) = how rare that word is
across all articles. Multiply them and you get a score that is high for words that are
frequent *here* but rare *everywhere else* — i.e. the words that actually characterise
this article. Words like "the" score near zero because they are everywhere.

**Why we need it.** Machine learning models take numbers, not text. TF-IDF is the
standard, fast, interpretable way to make that conversion. Interpretable matters for
us: because each number corresponds to one actual word, we can ask the trained model
"which words push you toward FAKE?" and get a readable answer. That is how we
discovered the model was cheating (see §5).

**In our project.** Vocabulary of 50,000 words; words must appear in at least 5
articles to be included.

### Word2Vec — the smarter numbers
**What it is.** Instead of one slot per word, Word2Vec learns a 150-number
"fingerprint" for each word, positioned so that words used in similar contexts land
near each other. "President" and "Senator" end up close; "President" and "banana" do
not. We average all the word fingerprints in an article to get one article fingerprint.

**Why we need it.** TF-IDF has no idea that "doctor" and "physician" are related — to
it they are two unrelated slots. Word2Vec captures that. This was our test of whether
*meaning-based* features generalise better than *word-matching* features.

**The result is our second-most-interesting finding.** On ISOT, Word2Vec is slightly
*worse* than TF-IDF (96.4% vs 97.6%). But on the unseen dataset it is clearly
**better: 63.2% vs 57.3%**. Meaning transfers across datasets; exact vocabulary does not.

### SparkNLP — the advanced NLP library *(scripted, not benchmarked)*
**What it is.** A third-party library (John Snow Labs) that bolts proper linguistic
tooling onto Spark: sentence splitting, lemmatisation, and pre-trained transformer
models including BERT.

**What lemmatisation would give us.** Reducing words to their dictionary form —
"running", "ran", "runs" all become "run". That shrinks the vocabulary and should help
the model see past surface word forms.

**What BERT would give us.** BERT reads a whole sentence at once and understands each
word *in context* — it knows "bank" means something different in "river bank" and
"bank loan". TF-IDF and Word2Vec both lose that completely.

**Honest status: this is our main gap.** The script exists and is correct
(`src/03_sparknlp_pipeline.py`, both pipelines written). The lemma run was started,
downloaded its models, and was **stopped before finishing** — the laptop was
overheating. No result was produced. **BERT was never run.** See §5.

### Streamlit — the dashboard
**What it is.** A Python library that turns a script into a web page. No HTML, no
JavaScript.

**Why we need it.** A classifier that prints to a terminal does not demonstrate a
*system*. The dashboard is what makes the real-time claim visible — the panel watches
numbers change while articles flow through.

**In our project.** `dashboard/app.py`, auto-refreshing every 2 seconds. Two tabs: a
**Live** tab reading the prediction sink, and an **Offline** tab showing the saved
evaluation results and confusion matrices.

### Parquet — how results are stored
**What it is.** A column-based file format. Instead of storing row by row, it stores
all of column A together, then all of column B.

**Why we need it.** Reading "just the confidence column" touches only that column's
bytes instead of the whole file, and because a column holds one data type it compresses
extremely well. It is the standard output format for Spark jobs.

---

## 3. How one article travels through the system

```
Article text
   │
   ├─ 1. Producer (04_producer.py) reads it and pushes JSON to Kafka
   │
   ├─ 2. Kafka holds it in the "news-stream" topic (3 partitions)
   │
   ├─ 3. Spark Structured Streaming wakes every 2s and collects new articles
   │
   ├─ 4. clean_text_col()  — the SAME function used in training
   │        strips "(Reuters)", datelines, URLs, image credits,
   │        unifies apostrophes, lowercases
   │
   ├─ 5. Length filter — under 20 words is skipped, not guessed at
   │        (training dropped these too, so the model never saw them)
   │
   ├─ 6. Saved MLlib PipelineModel loads and scores it
   │        tokenize → stopwords → count → TF-IDF → Logistic Regression
   │        output: label (FAKE/REAL) + probability
   │
   ├─ 7. Written twice: Parquet file (for the dashboard)
   │                    and Kafka "news-predictions" topic (for other consumers)
   │
   └─ 8. Dashboard picks it up within 2 seconds and the counters move
```

Measured end to end: **median 1.14 seconds, 95th percentile 2.06 seconds.**
About 1 second of that is just waiting for the next 2-second trigger.

---

## 4. Planned vs Done — the honest table

| # | What was planned | Status | Evidence |
|---|---|---|---|
| 1 | Dataset collection & cleaning | **DONE** | 44,898 → 38,342 articles; McIntire 6,197 added as unseen test set |
| 2 | Distributed processing in Spark | **DONE** | All 7 scripts are Spark jobs; local mode |
| 3 | NLP feature extraction | **PARTIAL** | TF-IDF ✅ Word2Vec ✅ SparkNLP lemma ❌ BERT ❌ |
| 4 | Train multiple ML models | **DONE** | 4 models + 1 combined, tuned on validation split |
| 5 | Model evaluation | **DONE** | Full metrics, confusion matrices, cross-dataset matrix, leakage ablation |
| 6 | End-to-end streaming pipeline | **DONE** | 1,000 articles replayed, 0 lost, 0 duplicated |
| 7 | Kafka messaging | **DONE** | Round-trip verified on both topics |
| 8 | Live dashboard | **DONE** | Streamlit, 2-second refresh, live + offline tabs |
| 9 | Transformer / BERT model | **NOT RUN** | Script written and reviewed; never executed |
| 10 | Multi-node cluster scaling | **NOT MEASURED** | Code is cluster-ready; only ever run on one laptop |
| 11 | Live RSS news source | **CODE READY** | `--mode rss` implemented; never run as a service |
| 12 | Git / GitHub version control | **NOT DONE** | No `.git` directory exists in the project |

**Score: 8 of 12 fully delivered, 1 partial, 3 not done.**

---

## 5. What's missing — in detail, and what to say about it

### Gap 1: BERT / SparkNLP was never benchmarked *(the big one)*

**What happened.** The script is written and correct — both the lemma pipeline
(DocumentAssembler → SentenceDetector → Tokenizer → Normalizer → Lemmatizer →
StopWordsCleaner → TF-IDF → LR) and the BERT pipeline (DocumentAssembler →
BertSentenceEmbeddings → EmbeddingsFinisher → LR). The lemma run was launched, it
downloaded SparkNLP and its pretrained models, and it was **deliberately stopped**
because the laptop was thermally throttling. It produced **no metrics**. BERT was
never started at all.

**Why it matters.** Slide 3 of the deck lists "Transformer-based NLP" as a core
motivation. It is the one original objective with nothing measured behind it.

**What to say:** *"The SparkNLP path is written and reviewed but not benchmarked —
we stopped the lemmatisation run on thermal grounds and never started BERT. What we
did do is test the underlying hypothesis with a cheaper method: Word2Vec dense
embeddings. They transfer measurably better than TF-IDF on unseen data, 63.2% versus
57.3%. That supports the direction BERT points in, and the BERT benchmark is the
first thing we'd run with cluster time."*

Do **not** quote literature BERT accuracies as if they were ours.

### Gap 2: Never run on more than one machine

**What happened.** Everything ran in Spark `local[2]` — two cores of one laptop. The
code is genuinely cluster-ready (nothing is hard-coded to one node), but "scales
horizontally" is an **untested claim**.

**What to say:** *"We've demonstrated the architecture, not the scaling. Moving to a
cluster is a master-URL change, but we haven't measured the speedup, so we're not
claiming a number."*

### Gap 3: No version control

There is no `.git` directory. Slide 7 lists "Git & GitHub — IN USE". **Either delete
that claim or run `git init` and commit tonight** — it takes two minutes and a panel
member may well ask to see the repo.

### Gap 4: Live RSS was never run as a service

`src/04_producer.py` has a working `--mode rss` that pulls real headlines. It has
never been left running. The demo replays held-out articles instead — which is
actually *better* for a demo, because replayed articles carry true labels so live
accuracy can be computed. Just don't claim a live news feed is running.

---

## 6. Things we have that weren't in the original plan

These are genuine additions and worth presenting as strengths:

1. **Leakage discovery and ablation.** We found that **99.21% of real articles contain
   the string "(Reuters)" versus 0.04% of fake ones**. A one-line rule that just checks
   for "(Reuters)" scores **99.5% on ISOT** — beating every model we trained — and
   **49.9% on McIntire**, which is literally coin-flip. That one experiment proves the
   dataset, not the model, was doing the work. We strip these artefacts before training.

2. **A second dataset.** McIntire (6,197 articles) is never trained on, so it measures
   true generalisation. Most student projects only report in-domain accuracy.

3. **A full cross-dataset matrix** — train on A, test on B, in every combination.

4. **The mixed-training result.** Training on both datasets lifts unseen-source accuracy
   from 60.4% to **82.3%** while in-domain stays at 96.9%. That is a concrete, measured
   argument that dataset diversity beats model sophistication.

---

## 7. The numbers you must know cold

**Models on the ISOT test split (5,805 articles) → unseen McIntire (6,197):**

| Model | ISOT acc | ISOT F1 | McIntire acc |
|---|---|---|---|
| Naive Bayes | 0.9321 | 0.9277 | 0.5575 |
| **Logistic Regression** | **0.9764** | **0.9741** | 0.5732 |
| Random Forest | 0.9547 | 0.9491 | 0.5722 |
| Word2Vec + LR | 0.9635 | 0.9600 | **0.6318** |

**Cross-dataset matrix** (McIntire column = 1,227-article holdout):

| | Test ISOT | Test McIntire |
|---|---|---|
| Train ISOT | 97.6% | 60.4% |
| Train McIntire | 63.8% | 91.8% |
| Train both | 96.9% | **82.3%** |

**Cleaning:** 44,898 → 38,342. Removed 677 short/empty, 5,879 exact duplicates.
Splits: 26,867 train / 5,670 val / 5,805 test.

**Streaming run:** 1,000 articles, 1,000 unique, 0 lost. Median latency 1,141.6 ms,
95th pct 2,055 ms. 45 micro-batches, 0.573 s Spark time each.
Live accuracy **96.93% on ISOT articles (n=488), 57.62% on McIntire (n=512)**,
**76.8% pooled** — the dashboard shows the pooled number, so be ready to explain it.

---

## 8. Slide numbers that need fixing

| Slide | Says | Should say |
|---|---|---|
| 4, 14, 17, 20, 21 | LR 97.3% | **97.6%** |
| 4, 14, 22 | unseen 58.0% | **57.3%** (full set) |
| 20 | test split 5,677 | **5,805** |
| 21 | ISOT→McIntire 57.3% in matrix | **60.4%** (matrix uses the holdout) |
| 21 | McIntire→McIntire 92.6% | **91.8%** |
| 21 | combined 96.6% / 79.2% | **96.9% / 82.3%** |
| 21 | holdout 1,181 | **1,227** |
| 8, 22 | median latency 1.8 s | **1.14 s** (95th pct **2.06 s**) |
| 8, 22 | 0.64 s per micro-batch | **0.573 s** |
| 22 | live 97.7% ISOT | **96.93%** |
| 7 | Git & GitHub IN USE | remove, or `git init` tonight |
| 20 | Art/s column | **delete it** — the two measured figures came from different core counts |
| 12 | Phase 3 "SparkNLP ✓" | mark **interrupted, no results** |

