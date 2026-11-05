"""
Stage 6 - Report figures (EDA + evaluation) from the cleaned data and metrics.json.
Writes PNGs to reports/figures/. Pure pandas/matplotlib - no Spark needed.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIGURES, PROCESSED, REPORTS  # noqa: E402

REAL_C, FAKE_C, THIRD_C = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlecolor": INK, "axes.titlelocation": "left",
})


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, name), facecolor="white")
    plt.close(fig)
    print("wrote", name)


def bar_labels(ax, bars, fmt="{:.1%}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, color=INK)


def main():
    m = json.load(open(os.path.join(REPORTS, "metrics.json")))
    isot = pd.read_parquet(os.path.join(PROCESSED, "isot_clean.parquet"), columns=["n_words", "label", "split"])

    # 1. EDA - article length by class
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 1500, 61)
    for lab, c, name in ((0, REAL_C, "Real"), (1, FAKE_C, "Fake")):
        ax.hist(isot[isot.label == lab].n_words.clip(upper=1500), bins=bins, alpha=0.6, color=c,
                label=f"{name} (median {int(isot[isot.label == lab].n_words.median())} words)")
    ax.set_title("ISOT after cleaning: article length by class")
    ax.set_xlabel("words per article (clipped at 1,500)"); ax.set_ylabel("articles"); ax.legend(frameon=False)
    save(fig, "eda_length.png")

    # 2. Leakage ablation
    la = m["leakage_ablation"]
    names = ["Rule: contains\n\"(Reuters)\"", "LR on raw text\n(artefacts kept)", "LR on cleaned text"]
    keys = ["rule_contains_reuters_tag", "lr_on_raw_text_with_artefacts", "lr_on_cleaned_text"]
    x = np.arange(3); w = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.2))
    b1 = ax.bar(x - w / 2, [la[k]["isot_test"]["accuracy"] for k in keys], w, color=REAL_C, label="ISOT test split")
    b2 = ax.bar(x + w / 2, [la[k]["mcintire"]["accuracy"] for k in keys], w, color=FAKE_C, label="McIntire (unseen dataset)")
    bar_labels(ax, b1); bar_labels(ax, b2)
    ax.set_xticks(x, names); ax.set_ylim(0, 1.08); ax.set_ylabel("accuracy")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Publisher artefacts inflate ISOT accuracy")
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.14))
    save(fig, "leakage_ablation.png")

    # 3. Model comparison (F1 on ISOT vs McIntire)
    rows = [(k.replace("_", " ").title(), v["isot_test"]["f1"], v["mcintire_cross_dataset"]["f1"])
            for k, v in m["main"].items()]
    rows += [(k, v["isot_test"]["f1"], v["mcintire_cross_dataset"]["f1"]) for k, v in m.get("extra_models", {}).items()]
    labels = [r[0].replace(" + ", "\n+ ") for r in rows]
    x = np.arange(len(rows)); w = 0.36
    fig, ax = plt.subplots(figsize=(max(8, 2 * len(rows)), 4.2))
    b1 = ax.bar(x - w / 2, [r[1] for r in rows], w, color=REAL_C, label="ISOT test split")
    b2 = ax.bar(x + w / 2, [r[2] for r in rows], w, color=FAKE_C, label="McIntire (unseen dataset)")
    bar_labels(ax, b1, "{:.3f}"); bar_labels(ax, b2, "{:.3f}")
    ax.set_xticks(x, labels); ax.set_ylim(0, 1.08); ax.set_ylabel("F1 (fake = positive)")
    ax.set_title("Model comparison: in-domain vs cross-dataset F1")
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.16))
    save(fig, "model_comparison.png")

    # 4. Confusion matrices
    fig, axes = plt.subplots(1, len(m["main"]), figsize=(4 * len(m["main"]), 3.6))
    for ax, (k, v) in zip(axes, m["main"].items()):
        cm = v["isot_test"]["confusion_matrix"]
        z = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(z, cmap="Blues"); ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{z[i, j]:,}", ha="center", va="center",
                        color="white" if z[i, j] > z.max() / 2 else INK, fontsize=12)
        ax.set_xticks([0, 1], ["pred real", "pred fake"]); ax.set_yticks([0, 1], ["real", "fake"])
        ax.set_title(k.replace("_", " ").title(), fontsize=11)
    fig.suptitle("Confusion matrices on the ISOT test split", x=0.02, ha="left", fontweight="bold", color=INK)
    save(fig, "confusion_matrices.png")

    # 5. Cross-dataset matrix
    cd = m["cross_dataset"]
    grid = np.array([[cd["train_isot__test_isot"]["accuracy"], cd["train_isot__test_mcintire_holdout"]["accuracy"]],
                     [cd["train_mcintire__test_isot"]["accuracy"], cd["train_mcintire__test_mcintire_holdout"]["accuracy"]],
                     [cd["train_combined__test_isot"]["accuracy"], cd["train_combined__test_mcintire_holdout"]["accuracy"]]])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.imshow(grid, cmap="Blues", vmin=0.4, vmax=1.0, aspect="auto"); ax.grid(False)
    for i in range(3):
        for j in range(2):
            ax.text(j, i, f"{grid[i, j]:.1%}", ha="center", va="center",
                    color="white" if grid[i, j] > 0.75 else INK, fontsize=13)
    ax.set_xticks([0, 1], ["test: ISOT", "test: McIntire"])
    ax.set_yticks([0, 1, 2], ["train: ISOT", "train: McIntire", "train: ISOT + McIntire"])
    ax.set_title("Cross-dataset accuracy (TF-IDF + LR)")
    save(fig, "cross_dataset.png")

    # 6. Top LR terms
    t = m["lr_top_terms"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, key, c, title in ((axes[0], "fake", FAKE_C, "Terms pushing towards FAKE"),
                              (axes[1], "real", REAL_C, "Terms pushing towards REAL")):
        words = t[key][:15][::-1]
        ax.barh([w for w, _ in words], [abs(v) for _, v in words], color=c, height=0.7)
        ax.set_title(title, fontsize=11); ax.set_xlabel("|LR coefficient|")
    save(fig, "lr_top_terms.png")


if __name__ == "__main__":
    main()
