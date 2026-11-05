"""Summarise a streaming run (streaming/predictions + batch_metrics) into reports/streaming_test.json."""
import glob, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPORTS, STREAM_DIR

d = pd.read_parquet(os.path.join(STREAM_DIR, "predictions"))
b = pd.DataFrame([json.load(open(f)) for f in glob.glob(os.path.join(STREAM_DIR, "batch_metrics", "*.json"))])
b = b[b.rows > 0]
lab = d[d.true_label.notna()]
out = {
    "articles_classified": int(len(d)), "unique_ids": int(d.id.nunique()),
    "flagged_fake": int((d.prediction == 1).sum()), "classified_real": int((d.prediction == 0).sum()),
    "live_accuracy_all_labelled": round(float((lab.prediction == lab.true_label).mean()), 4),
    "live_accuracy_by_source": {s: {"accuracy": round(float((g.prediction == g.true_label).mean()), 4), "n": int(len(g))}
                                for s, g in lab.groupby("source")},
    "latency_ms": {k: round(float(v), 1) for k, v in d.latency_ms.describe(percentiles=[.5, .95]).items()
                   if k in ("50%", "95%", "mean", "max")},
    "micro_batches": int(len(b)), "mean_batch_rows": round(float(b.rows.mean()), 1),
    "mean_batch_seconds": round(float(b.seconds.mean()), 3),
    "model": d.model.iloc[0],
}
json.dump(out, open(os.path.join(REPORTS, "streaming_test.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
