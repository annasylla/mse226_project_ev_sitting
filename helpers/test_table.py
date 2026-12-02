"""
MS&E 226 project -- the holdout evaluation table for the report, as an image.

Run after models/test_evaluation.ipynb:  python helpers/test_table.py

Writes figures/13_test_evaluation_table.png: the selected model (XGBoost, Set A) and the base rate, scored
in Part 1 cross-validation and on the holdout, with the same three metrics as figure 09. Same layout
and style as figure 09. Needs only results/, not the holdout file.

The cross-validation cells come from the per-fold scores, through model_table.rows(), exactly as in
figure 09: results/test_scores.csv is already rounded to 4 decimals, so rounding it again to 3 would
put the base rate's log loss at 0.471 here and 0.472 there.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from model_table import BAND, INK, METRICS, MUTED, rows   # same colours, metrics, decimals and CV numbers as figure 09

ROOT = Path(__file__).resolve().parents[1]     # repo root, whatever folder this is run from
SCORES = ROOT / "results/test_scores.csv"
OUT = ROOT / "figures/13_test_evaluation_table.png"
# name in test_scores.csv -> (label, row of figure 09's table as (model, set))
MODELS = {"Base rate": ("Base rate", ("Base rate", "—")),
          "XGBoost": ("XGBoost (Set A)", ("XGBoost", "A"))}


def main():
    scores = pd.read_csv(SCORES).set_index(["model", "metric"])
    cv = rows().set_index(["model", "set"])
    split = json.loads((ROOT / "data/processed/split_log.json").read_text())

    # The base rate predicts about 0.18 for every tract, below the 0.5 threshold, so it calls every tract
    # "no charger" and its accuracy is exactly the share of tracts without one.
    share = {k: 1 - scores.loc[("Base rate", "accuracy"), col] for k, col in (("cv", "cv_mean"), ("test", "test"))}
    groups = [("cv", f"Cross-validation  ·  {split['n_train']:,} tracts, {share['cv']:.1%} with a charger"),
              ("test", f"Holdout  ·  {split['n_test']:,} tracts, {share['test']:.1%} with a charger")]

    # Layout in inches, as in model_table.py: one axes over the whole figure, y growing downwards.
    width, row_h, pad = 6.6, 0.27, 0.08
    label_x = pad
    col_center = [3.05, 4.45, 5.75]
    lines = ["header"] + [item for g in groups for item in [("group", g)] + [("row", g[0], m) for m in MODELS]]
    height = row_h * (len(lines) + 0.6) + 0.5
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)

    def text(x, y, s, **kw):
        ax.text(x, y, s, **{"va": "center", "fontsize": 9.5, "color": INK, **kw})

    def metric_cells(y, model, where):
        for c, (m, _, dec) in zip(col_center, METRICS.values()):
            # CV: mean over the 5 folds. Holdout: one number, the model is scored once.
            value = cv.loc[MODELS[model][1], f"{m}_mean"] if where == "cv" else scores.loc[(model, m), "test"]
            text(c + 0.07, y, f"{value:.{dec}f}", ha="center")

    y = pad
    ax.axhline(y, color=INK, lw=1.1)
    y -= row_h / 2 - 0.02
    for line in lines:
        y += row_h
        if line == "header":
            text(label_x, y, "Model", fontweight="bold")
            for c, head in zip(col_center, METRICS):
                text(c + 0.07, y, head, ha="center", fontweight="bold")
            ax.axhline(y + row_h / 2 + 0.01, color=INK, lw=0.6)
            y += 0.04
        elif line[0] == "group":
            ax.add_patch(plt.Rectangle((0, y - row_h / 2), width, row_h, color=BAND, lw=0))
            text(label_x, y, line[1][1], fontweight="bold", fontsize=8.5, color=MUTED)
        else:
            _, where, model = line
            text(label_x + 0.12, y, MODELS[model][0])
            metric_cells(y, model, where)
    y += row_h / 2 + 0.04
    ax.axhline(y, color=INK, lw=1.1)

    note = ("Cross-validation: mean of each metric over the 5 folds of the training set. Holdout: scored once,\n"
            "after refitting on the full training set. Lower is better for log loss, higher for ROC AUC and PR AUC.")
    ax.text(label_x, y + 0.1, note, va="top", fontsize=7.5, color=MUTED, linespacing=1.5)

    fig.savefig(OUT, dpi=300, facecolor="white")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
