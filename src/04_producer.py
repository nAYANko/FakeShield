"""
Stage 4a - News producer.

Publishes articles as JSON events to Kafka topic `news-stream` (or, with
--sink file, as small JSON-lines files in streaming/inbox/ so the whole
pipeline can be demoed without a Kafka broker).

Modes
  replay : stream held-out articles (ISOT test split + McIntire) that the
           model never trained on. They carry their true label, so the
           dashboard can show live accuracy.
  rss    : poll real RSS feeds (no labels) - the "live news source" layer.

Examples
  python src/04_producer.py --mode replay --rate 5 --limit 2000
  python src/04_producer.py --mode rss --interval 60
  python src/04_producer.py --mode replay --sink file --rate 10
"""
import argparse
import json
import os
import random
import sys
import time
import uuid
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROCESSED, STREAM_DIR  # noqa: E402

DEFAULT_FEEDS = [
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://rss.nytimes.com/services/xml/rss/nyt/World.xml",
    "https://www.theguardian.com/world/rss",
    "https://feeds.npr.org/1001/rss.xml",
    "https://www.aljazeera.com/xml/rss/all.xml",
]


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class KafkaSink:
    def __init__(self, servers, topic):
        from kafka import KafkaProducer
        self.topic = topic
        self.p = KafkaProducer(bootstrap_servers=servers, linger_ms=20, acks="all",
                               value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                               key_serializer=lambda k: k.encode("utf-8"))

    def send(self, event):
        self.p.send(self.topic, key=event["id"], value=event)

    def flush(self):
        self.p.flush()


class FileSink:
    """Writes micro-files atomically (write tmp, then rename) for Spark's file source."""
    def __init__(self, directory, batch=10):
        self.dir, self.batch, self.buf = directory, batch, []
        os.makedirs(directory, exist_ok=True)

    def send(self, event):
        self.buf.append(event)
        if len(self.buf) >= self.batch:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        name = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.json"
        tmp = os.path.join(self.dir, "." + name)
        with open(tmp, "w") as f:
            f.write("\n".join(json.dumps(e) for e in self.buf))
        os.replace(tmp, os.path.join(self.dir, name))
        self.buf = []


def replay_events(limit, seed):
    import pandas as pd
    isot = pd.read_parquet(os.path.join(PROCESSED, "isot_clean.parquet"),
                           columns=["title", "text", "label", "split"])
    isot = isot[isot.split == "test"].assign(source="ISOT test split")
    mc = pd.read_parquet(os.path.join(PROCESSED, "mcintire_clean.parquet"),
                         columns=["title", "text", "label"]).assign(source="McIntire (unseen dataset)")
    df = pd.concat([isot.drop(columns="split"), mc]).sample(frac=1.0, random_state=seed)
    for row in df.head(limit).itertuples():
        yield {"id": uuid.uuid4().hex, "title": row.title or "", "text": row.text or "",
               "source": row.source, "true_label": int(row.label)}


def rss_events(feeds, seen):
    import feedparser
    for url in feeds:
        try:
            feed = feedparser.parse(url)
        except Exception as e:  # network errors should not kill the producer
            print(f"[rss] {url}: {e}")
            continue
        for e in feed.entries:
            key = e.get("link") or e.get("id") or e.get("title")
            if not key or key in seen:
                continue
            seen.add(key)
            text = e.get("summary", "") or ""
            yield {"id": uuid.uuid4().hex, "title": e.get("title", ""), "text": text,
                   "source": feed.feed.get("title", url), "url": e.get("link"), "true_label": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["replay", "rss"], default="replay")
    ap.add_argument("--sink", choices=["kafka", "file"], default="kafka")
    ap.add_argument("--bootstrap", default=os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092"))
    ap.add_argument("--topic", default="news-stream")
    ap.add_argument("--rate", type=float, default=5.0, help="articles per second (replay)")
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--interval", type=int, default=60, help="seconds between RSS polls")
    ap.add_argument("--feeds", nargs="*", default=DEFAULT_FEEDS)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    sink = KafkaSink(a.bootstrap, a.topic) if a.sink == "kafka" else FileSink(os.path.join(STREAM_DIR, "inbox"))
    sent = 0
    try:
        if a.mode == "replay":
            gap = 1.0 / a.rate
            for ev in replay_events(a.limit, a.seed):
                ev["sent_at"] = now_iso()
                sink.send(ev)
                sent += 1
                if sent % 50 == 0:
                    sink.flush(); print(f"[producer] sent {sent}")
                time.sleep(gap * random.uniform(0.5, 1.5))
        else:
            seen = set()
            while True:
                for ev in rss_events(a.feeds, seen):
                    ev["sent_at"] = now_iso(); sink.send(ev); sent += 1
                sink.flush(); print(f"[producer] {sent} RSS items sent; sleeping {a.interval}s")
                time.sleep(a.interval)
    except KeyboardInterrupt:
        pass
    finally:
        sink.flush()
        print(f"[producer] done, {sent} events")


if __name__ == "__main__":
    main()
