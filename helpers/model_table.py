"""
MS&E 226 project -- the model comparison table for the report, as an image.

Run after any model's results change:  python helpers/model_table.py

Writes figures/09_model_comparison_table.png: one row per model and feature set, each cell "mean (std)"
across the 5 shared folds, the best value in each column in bold. Only the three metrics the report
uses: log-loss (primary), ROC AUC and PR AUC. Brier ranks the models exactly like log-loss, and
accuracy barely moves off the base rate's 0.82.

The numbers come from the per-fold scores in results/, picking each notebook's chosen model from its
*_best_params.json, as results/model_comparison.csv does. That CSV is already rounded to 4 decimals,
so rounding it again to 3 would put some cells one digit off.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evaluate import FEATURE_SETS

ROOT = Path(__file__).resolve().parents[1]     # repo root, whatever folder this is run from
RESULTS = ROOT / "results"
OUT = ROOT / "figures/09_model_comparison_table.png"

# column header -> metric in the per-fold files, whether lower is better, and decimals shown. Log-loss
# keeps 3: the models differ by 0.003 to 0.02, so 2 would show the top four as one number.
METRICS = {"Log loss": ("log_loss", True, 3), "ROC AUC": ("roc_auc", False, 2), "PR AUC": ("pr_auc", False, 2)}
SETS = ("A", "B")
INK, MUTED, BAND = "#1a1a1a", "#6b6a66", "#f1f0ec"
# Arial where available (it ships a real bold, which Helvetica Neue's .ttc does not expose to
# matplotlib); DejaVu Sans is the fallback everywhere else.
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]


def chosen_models():
    """(label, set, per-fold file, model name in that file) for every row of the table."""
    best = {k: json.loads((RESULTS / f"{k}_best_params.json").read_text())["sets"] for k in ("xgb", "rf", "tree")}
    out = [("Base rate", "—", "logit_cv_folds.csv", "base rate")]
    for s in SETS:
        out += [("XGBoost", s, "xgb_cv_folds.csv", best["xgb"][s]["model"]),
                ("Random forest", s, "rf_cv_folds.csv", best["rf"][s]["model"]),
                ("Ridge logistic + interaction", s, "logit_cv_folds.csv", f"ridge + interaction [{s}]"),
                ("Single tree", s, "tree_cv_folds.csv", best["tree"][s]["best"]["model"])]
    return out


def rows():
    """Mean and std across folds per chosen model: base rate first, then each set by log-loss."""
    out = []
    for label, s, file, name in chosen_models():
        folds = pd.read_csv(RESULTS / file)
        folds = folds[folds["model"] == name]
        if len(folds) != 5:
            raise ValueError(f"{file}: expected 5 folds for {name!r}, found {len(folds)}")
        out.append({"model": label, "set": s,
                    **{f"{m}_{stat}": folds[m].agg(stat) for m, *_ in METRICS.values() for stat in ("mean", "std")}})
    table = pd.DataFrame(out)
    return pd.concat([table[table["set"] == "—"],
                      table[table["set"] != "—"].sort_values(["set", "log_loss_mean"])], ignore_index=True)


def main():
    table = rows()
    best = {m: table[f"{m}_mean"].min() if low else table[f"{m}_mean"].max()
            for m, low, _ in METRICS.values()}
    n_covariates = {s: len(FEATURE_SETS[s]) for s in SETS}

    # Layout in inches: one axes over the whole figure, y growing downwards.
    width, row_h, pad = 6.6, 0.27, 0.08
    label_x = pad
    col_center = [3.05, 4.45, 5.75]           # centre of each metric column
    lines = (["header", "base"] + [item for s in SETS for item in [("group", s)] +
                                   [("row", i) for i in table.index[table["set"] == s]]])
    height = row_h * (len(lines) + 0.6) + 0.5
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)

    def text(x, y, s, **kw):
        ax.text(x, y, s, **{"va": "center", "fontsize": 9.5, "color": INK, **kw})

    def metric_cells(y, r):
        for c, (m, _, dec) in zip(col_center, METRICS.values()):
            mean, std = r[f"{m}_mean"], r[f"{m}_std"]
            bold = round(mean, dec) == round(best[m], dec)       # ties at the shown precision too
            # mean right-aligned and std left-aligned on either side of the column centre, so the
            # decimal points line up down each column
            text(c + 0.05, y, f"{mean:.{dec}f}", ha="right", fontweight="bold" if bold else "normal")
            text(c + 0.09, y, f"({std:.{dec}f})", ha="left", color=MUTED)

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
        elif line == "base":
            r = table[table["set"] == "—"].iloc[0]
            text(label_x, y, r["model"])
            metric_cells(y, r)
        elif line[0] == "group":
            s = line[1]
            ax.add_patch(plt.Rectangle((0, y - row_h / 2), width, row_h, color=BAND, lw=0))
            text(label_x, y, f"Set {s}  ·  {n_covariates[s]} covariates", fontweight="bold",
                 fontsize=8.5, color=MUTED)
        else:
            r = table.loc[line[1]]
            text(label_x + 0.12, y, r["model"])
            metric_cells(y, r)
    y += row_h / 2 + 0.04
    ax.axhline(y, color=INK, lw=1.1)

    note = ("Mean (standard deviation) of each metric over the 5 cross-validation folds of the training set.\n"
            "Lower is better for log loss, higher for ROC AUC and PR AUC. Bold: best value in each column.")
    ax.text(label_x, y + 0.1, note, va="top", fontsize=7.5, color=MUTED, linespacing=1.5)

    fig.savefig(OUT, dpi=300, facecolor="white")
    print(table.round(4).to_string(index=False))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
