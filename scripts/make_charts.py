"""Redraw the two README charts from the score files in results/.

    python scripts/make_charts.py

Reads results/pope/scores.json and results/scienceqa/scores.json (written by
score_pope.py and score_scienceqa.py) and writes assets/pope_results.png and
assets/scienceqa_results.png. The red reference values are the LLaVA-1.5 7B numbers
from LLaVA's docs/MODEL_ZOO.md (POPE 85.9, ScienceQA 66.8).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_POPE_F1 = 85.9
PAPER_SQA_IMG = 66.8


def pope_chart():
    scores = json.load(open(os.path.join(ROOT, "results", "pope", "scores.json")))
    splits = ["random", "popular", "adversarial"]
    metrics = ["accuracy", "precision", "recall", "f1"]
    colours = ["#c9d6e6", "#8fb0d6", "#3b6ea5", "#1f3f66"]
    fig, ax = plt.subplots(figsize=(7.4, 3.9), dpi=150)
    x, w = np.arange(3), 0.2
    for i, m in enumerate(metrics):
        values = [scores[s][m] for s in splits]
        ax.bar(x + (i - 1.5) * w, values, w, color=colours[i], label="F1" if m == "f1" else m.capitalize())
        for xi, v in zip(x, values):
            ax.text(xi + (i - 1.5) * w, v + 0.4, f"{v:.1f}", ha="center", fontsize=7)
    ax.axhline(PAPER_POPE_F1, color="#c0392b", ls="--", lw=1)
    ax.text(2.55, PAPER_POPE_F1 + 0.4, f"paper F1 (7B): {PAPER_POPE_F1}", fontsize=7, color="#c0392b", ha="right")
    ax.set_xticks(x, [f"{s.capitalize()}\n({scores[s]['n']:,} questions)" for s in splits], fontsize=9)
    ax.set_ylim(70, 102)
    ax.set_ylabel("%")
    ax.set_title("POPE object hallucination test, LLaVA-1.5-7B (4-bit)", fontsize=10)
    ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "assets", "pope_results.png"))


def scienceqa_chart():
    scores = json.load(open(os.path.join(ROOT, "results", "scienceqa", "scores.json")))
    groups = ["text only", "with image (image not given)", "all"]
    labels = [f"Text-only questions\n({scores['text only']['total']:,})",
              f"Image questions,\nimage not given ({scores['with image (image not given)']['total']:,})",
              f"All test questions\n({scores['all']['total']:,})"]
    values = [scores[g]["accuracy"] for g in groups]
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    ax.bar(range(3), values, 0.55, color=["#8fb0d6", "#c9d6e6", "#3b6ea5"])
    for i, v in enumerate(values):
        ax.text(i, v / 2, f"{v:.1f}%", ha="center", fontsize=9, color="#1f2d3d" if i == 1 else "white")
    ax.plot([0.67, 1.33], [PAPER_SQA_IMG, PAPER_SQA_IMG], color="#c0392b", lw=2)
    ax.text(1, PAPER_SQA_IMG + 2.2, f"paper: {PAPER_SQA_IMG}% with images (7B)", fontsize=7.5, color="#c0392b", ha="center")
    ax.set_xticks(range(3), labels, fontsize=8)
    ax.set_ylim(0, 80)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("ScienceQA test set, LLaVA-1.5-7B (4-bit), run without images", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "assets", "scienceqa_results.png"))


if __name__ == "__main__":
    pope_chart()
    scienceqa_chart()
    print("wrote assets/pope_results.png and assets/scienceqa_results.png")
