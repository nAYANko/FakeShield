"""
FakeShield - live detection dashboard (Streamlit).

Reads the Parquet sink written by src/05_stream_classifier.py and the offline
evaluation results in reports/metrics.json.  Every number on the "Live" tab is
computed from articles the streaming job has actually classified.

    streamlit run dashboard/app.py
"""
import glob
import json
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_DIR = os.path.join(ROOT, "streaming", "predictions")
BATCH_DIR = os.path.join(ROOT, "streaming", "batch_metrics")
METRICS = os.path.join(ROOT, "reports", "metrics.json")

FAKE_C, REAL_C = "#eb6834", "#2a78d6"  # categorical slots: orange = fake, blue = real

st.set_page_config(page_title="FakeShield", page_icon="🛡️", layout="wide")
st.title("🛡️ FakeShield · Detection Dashboard")
st.caption("Kafka → Spark Structured Streaming → Spark MLlib (TF-IDF) → Streamlit")


def load_predictions() -> pd.DataFrame:
    files = glob.glob(os.path.join(PRED_DIR, "*.parquet"))
    if not files:
        return pd.DataFrame()
    try:
        df = pd.read_parquet(PRED_DIR)
    except Exception:  # a file may be mid-write; read the complete ones
        parts = []
        for f in files:
            try:
                parts.append(pd.read_parquet(f))
            except Exception:
                pass
        df = pd.concat(parts) if parts else pd.DataFrame()
    if not df.empty:
        df = df.drop_duplicates("id").sort_values("processed_ts")
    return df


def load_batches() -> pd.DataFrame:
    rows = []
    for f in glob.glob(os.path.join(BATCH_DIR, "*.json")):
        try:
            with open(f) as fh:
                rows.append(json.load(fh))
        except Exception:
            pass
    return pd.DataFrame(rows)


live_tab, offline_tab = st.tabs(["Live stream", "Offline evaluation"])

with live_tab:
    @st.fragment(run_every="2s")
    def live():
        df = load_predictions()
        if df.empty:
            st.info("Waiting for the streaming job… start the producer and "
                    "`src/05_stream_classifier.py` (see README).")
            return
        labelled = df[df.true_label.notna()]
        live_acc = (labelled.prediction == labelled.true_label).mean() if len(labelled) else None
        batches = load_batches()
        busy = batches[batches.rows > 0] if not batches.empty else batches

        k = st.columns(6)
        k[0].metric("Articles processed", f"{len(df):,}")
        k[1].metric("Flagged as fake", f"{(df.prediction == 1).sum():,}")
        k[2].metric("Classified real", f"{(df.prediction == 0).sum():,}")
        k[3].metric("Live accuracy", f"{live_acc:.1%}" if live_acc is not None else "—",
                    help=f"Measured on {len(labelled):,} replayed articles that carry a true label")
        k[4].metric("Median latency", f"{df.latency_ms.median():,.0f} ms",
                    help="Producer send → prediction written (includes micro-batch wait)")
        k[5].metric("Throughput",
                    f"{busy.rows.sum() / busy.seconds.sum():,.0f} art/s" if len(busy) else "—",
                    help="Articles per second of Spark micro-batch processing time (includes fixed per-batch overhead, so it rises with load)")

        c1, c2 = st.columns([2, 1])
        ts = df.set_index("processed_ts").groupby([pd.Grouper(freq="10s"), "label"]).size() \
               .rename("articles").reset_index()
        c1.plotly_chart(px.area(ts, x="processed_ts", y="articles", color="label",
                                color_discrete_map={"FAKE": FAKE_C, "REAL": REAL_C},
                                title="Classifications over time (10 s buckets)"),
                        width="stretch")
        c2.plotly_chart(px.pie(df, names="label", color="label", hole=0.55,
                               color_discrete_map={"FAKE": FAKE_C, "REAL": REAL_C},
                               title="Fake vs real"), width="stretch")

        c3, c4 = st.columns(2)
        c3.plotly_chart(px.histogram(df, x="p_fake", nbins=40, color="label",
                                     color_discrete_map={"FAKE": FAKE_C, "REAL": REAL_C},
                                     title="Model confidence: P(fake)"), width="stretch")
        if len(labelled):
            by_src = labelled.assign(correct=labelled.prediction == labelled.true_label) \
                             .groupby("source").correct.agg(["mean", "size"]).reset_index()
            fig = px.bar(by_src, x="source", y="mean", text=by_src["mean"].map("{:.1%}".format),
                         title="Live accuracy by source dataset", range_y=[0, 1])
            fig.update_traces(customdata=by_src["size"], hovertemplate="%{x}: %{y:.1%} on %{customdata} articles")
            c4.plotly_chart(fig, width="stretch")
        else:
            c4.plotly_chart(px.histogram(df, x="latency_ms", nbins=40, title="End-to-end latency (ms)"),
                            width="stretch")

        st.subheader("Recent classification feed")
        feed = df.sort_values("processed_ts", ascending=False).head(25).copy()
        feed["P(fake)"] = feed.p_fake.round(3)
        feed["truth"] = feed.true_label.map({1: "FAKE", 0: "REAL"}).fillna("unknown")
        st.dataframe(feed[["processed_ts", "label", "P(fake)", "truth", "source", "title", "latency_ms"]],
                     hide_index=True, width="stretch")

    live()

with offline_tab:
    if not os.path.exists(METRICS):
        st.info("Run `python src/02_train_baselines.py` to produce reports/metrics.json.")
    else:
        m = json.load(open(METRICS))
        rows = []
        for name, r in m["main"].items():
            for ds, key in (("ISOT test", "isot_test"), ("McIntire (unseen)", "mcintire_cross_dataset")):
                s = r[key]
                rows.append({"model": name.replace("_", " ").title(), "evaluated on": ds,
                             "accuracy": s["accuracy"], "precision": s["precision"],
                             "recall": s["recall"], "F1": s["f1"]})
        for name, r in m.get("extra_models", {}).items():
            for ds, key in (("ISOT test", "isot_test"), ("McIntire (unseen)", "mcintire_cross_dataset")):
                s = r[key]
                rows.append({"model": name, "evaluated on": ds, "accuracy": s["accuracy"],
                             "precision": s["precision"], "recall": s["recall"], "F1": s["f1"]})
        res = pd.DataFrame(rows)
        st.subheader("Model comparison — same split, same metrics")
        st.plotly_chart(px.bar(res, x="model", y="F1", color="evaluated on", barmode="group",
                               color_discrete_sequence=["#2a78d6", "#eb6834"], range_y=[0, 1], text=res.F1.map("{:.3f}".format)),
                        width="stretch")
        st.dataframe(res.style.format({c: "{:.4f}" for c in ["accuracy", "precision", "recall", "F1"]}),
                     hide_index=True, width="stretch")

        st.subheader("Leakage ablation")
        la = m["leakage_ablation"]
        st.dataframe(pd.DataFrame([
            {"setting": k.replace("_", " "), "ISOT test accuracy": v["isot_test"]["accuracy"],
             "McIntire accuracy": v["mcintire"]["accuracy"]} for k, v in la.items()]),
            hide_index=True, width="stretch")

        st.subheader("Confusion matrices (ISOT test)")
        cols = st.columns(len(m["main"]))
        for col, (name, r) in zip(cols, m["main"].items()):
            cm = r["isot_test"]["confusion_matrix"]
            z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
            fig = go.Figure(go.Heatmap(z=z, x=["pred REAL", "pred FAKE"], y=["REAL", "FAKE"],
                                       text=z, texttemplate="%{text}", colorscale="Blues", showscale=False))
            fig.update_layout(title=name.replace("_", " ").title(), height=300, yaxis_autorange="reversed")
            col.plotly_chart(fig, width="stretch")
