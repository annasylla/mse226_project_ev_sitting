"""
MS&E 226 -- build the oral-presentation figures into figures/presentation/.

Run from anywhere:  python helpers/build_presentation_figures.py [fig_a fig_c ...]
With no arguments it builds all of them.

Separate from helpers/export_figures.py on purpose: that one lifts the report's figures out of
notebook outputs, and those are fixed by the submitted Part 1. These are rebuilt from the saved
results and the data, sparser and in much larger type, for a room.
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "helpers"))

from evaluate import FEATURE_SETS, OUTCOME, design_matrices
from impute import apply_imputer, load_params
from presentation_style import (BG, BLUE, FAINT, GREEN, GREY, INK, ORANGE, TITLE_FONT,
                                apply_style, save, title)

OUT = ROOT / "figures" / "presentation"
LOG_COLS = ["pop_density_km2", "housing_density_km2", "land_km2", "diesel_pm", "zero_vehicle_share",
            "dist_highway_km", "dist_substation_km", "median_hh_income"]

PRETTY = {
    "pop_density_km2": "Population density", "land_km2": "Tract area",
    "diesel_pm": "Diesel PM", "traffic": "Traffic volume",
    "median_hh_income": "Median household income", "sb535_dac": "Disadvantaged community",
    "zero_vehicle_share": "Households without a car", "sf_detached_share": "Single-family detached",
    "dist_highway_km": "Distance to highway", "urban_class_urban": "Urban (vs rural)",
    "urban_class_suburban": "Suburban (vs rural)", "no_household": "No housing units (flag)",
    "income_suppressed": "Income suppressed (flag)",
    "density_x_urban_class_urban": "Density x urban", "density_x_urban_class_suburban": "Density x suburban",
    "const": "Intercept",
}


def wilson(rate, n, z=1.96):
    c = (rate + z**2 / (2*n)) / (1 + z**2 / n)
    h = z * np.sqrt(rate*(1-rate)/n + z**2/(4*n**2)) / (1 + z**2 / n)
    return c - h, c + h


# ---------------------------------------------------------------- shared model fit

_CACHE = {}


def inference_fits():
    """The Part 2 specification fitted on development and on holdout. Cached: four figures use it."""
    if "fits" in _CACHE:
        return _CACHE["fits"]
    dev = pd.read_csv("data/processed/train.csv", dtype={"GEOID": str, "county_fips": str})
    hold = pd.read_csv("data/holdout/test.csv", dtype={"GEOID": str, "county_fips": str})
    a, b = apply_imputer(dev, load_params()), apply_imputer(hold, load_params())
    Xa, Xb = design_matrices(a, b, FEATURE_SETS["B"])

    def prep(X):
        X = X.copy()
        for c in LOG_COLS:
            if c in X.columns:
                X[c] = np.log1p(X[c])
        for d in [c for c in X.columns if c.startswith("urban_class_")]:
            X[f"density_x_{d}"] = X["pop_density_km2"] * X[d]
        return sm.add_constant(X, has_constant="add")

    Xa, Xb = prep(Xa), prep(Xb)
    # Robust (sandwich, HC0) standard errors, matching inference_logistic.ipynb.
    out = (sm.Logit(a[OUTCOME], Xa).fit(disp=0, cov_type="HC0"),
           sm.Logit(b[OUTCOME], Xb).fit(disp=0, cov_type="HC0"), Xa, Xb, a, b)
    _CACHE["fits"] = out
    return out


# ---------------------------------------------------------------- A. the 2x2

def fig_a():
    """Slide 2 -- the decision framing. Conceptual, nothing computed."""
    cells = [  # (col, row, heading, body, highlighted)
        (0, 1, "Already served", "Good siting conditions,\nand a charger exists.", False),
        (1, 1, "Unexpected site", "A charger despite weak\ndemand and infrastructure.", False),
        (0, 0, "Coverage gap", "Good siting conditions,\nbut no charger yet.", True),
        (1, 0, "Hard to serve", "Weak demand and infrastructure.\nA charger alone may not help.", False),
    ]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    w, h, gap = 1.0, 0.72, 0.06
    for col, row, head, body, hot in cells:
        x, y = col * (w + gap), row * (h + gap)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                    facecolor=GREEN if hot else "#efeeea",
                                    edgecolor=GREEN if hot else GREY, linewidth=2 if hot else 1.2))
        fg = BG if hot else INK
        ax.text(x + w/2, y + h*0.66, head, ha="center", va="center", fontsize=19,
                fontfamily=TITLE_FONT, color=fg)
        ax.text(x + w/2, y + h*0.36, body, ha="center", va="center", fontsize=14,
                color=fg, linespacing=1.5)
        if hot:
            ax.text(x + w/2, y + h*0.11, "F U N D   H E R E", ha="center", va="center",
                    fontsize=12, color=BG, fontweight="bold")

    ax.text(w/2, 2*h + 2*gap - 0.02, "Looks like charger tracts", ha="center", fontsize=16, color=INK)
    ax.text(w + gap + w/2, 2*h + 2*gap - 0.02, "Doesn't look like charger tracts", ha="center", fontsize=16, color=INK)
    ax.text(-0.09, h + gap + h/2, "Has a\ncharger", ha="right", va="center", fontsize=16,
            color=INK, linespacing=1.4)
    ax.text(-0.09, h/2, "No\ncharger", ha="right", va="center", fontsize=16, color=INK, linespacing=1.4)

    ax.set_xlim(-0.5, 2*w + gap + 0.05)
    ax.set_ylim(-0.12, 2*h + 2*gap + 0.22)
    ax.axis("off")
    fig.text(0.5, 0.0, "Siting conditions = local demand and infrastructure (traffic, highway access, "
             "housing mix, density).\nAssumption: tracts that resemble today's charger tracts are "
             "good places for a charger.", ha="center", va="top", fontsize=12.5, color=INK,
             linespacing=1.5)
    title(fig, "The deliverable is the gap, not the prediction", size=21, x=0.5, y=1.0, ha="center")
    save(fig, OUT / "a_decision_matrix.png")


# ---------------------------------------------------------------- B. the map

def fig_b():
    """Slide 3 -- one row is one tract, and where the chargers are."""
    import geopandas as gpd
    full = pd.read_csv("data/processed/ca_tracts_dataset.csv", dtype={"GEOID": str})
    tracts = gpd.read_file("data/raw/tl_2024_06_tract.zip", columns=["GEOID"]).to_crs(3310)
    tracts = tracts.merge(full[["GEOID", OUTCOME]], on="GEOID", how="left")

    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_axes([0.0, 0.0, 0.56, 0.92])
    inset = fig.add_axes([0.56, 0.08, 0.42, 0.78])
    for a, lw in ((ax, 0.0), (inset, 0.15)):
        tracts[tracts[OUTCOME].isna()].plot(ax=a, color="white", edgecolor=GREY, linewidth=lw)
        tracts[tracts[OUTCOME] == 0].plot(ax=a, color=GREY, edgecolor="white", linewidth=lw)
        tracts[tracts[OUTCOME] == 1].plot(ax=a, color=GREEN, edgecolor="white", linewidth=lw)
        a.set_axis_off()

    x0, y0, x1, y1 = gpd.GeoSeries(gpd.points_from_xy([-118.75, -117.55], [33.6, 34.35]),
                                   crs=4326).to_crs(3310).total_bounds
    inset.set_xlim(x0, x1); inset.set_ylim(y0, y1)
    inset.text(0.5, -0.05, "Greater Los Angeles", transform=inset.transAxes, ha="center",
               fontsize=15, color=INK)
    n1 = int((tracts[OUTCOME] == 1).sum())
    ax.text(0.5, -0.03, f"All 9,106 California tracts — {n1:,} contain a DC fast charger ({n1/9106:.0%})",
            transform=ax.transAxes, ha="center", fontsize=15, color=INK)
    title(fig, "One row is one census tract", size=21, x=0.02, y=0.99, ha="left")
    save(fig, OUT / "b_tract_map.png")


# ---------------------------------------------------------------- C. performance

def fig_c():
    """Slide 4 -- model comparison, and the gap to baseline holding on the holdout."""
    comp = pd.read_csv("results/model_comparison.csv")
    test = pd.read_csv("results/test_scores.csv")
    comp = comp.sort_values("log_loss_mean", ascending=False).reset_index(drop=True)
    base = comp.loc[comp["model"] == "Base rate", "log_loss_mean"].iloc[0]
    rows = comp[comp["model"] != "Base rate"]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [2.0, 1.0]})
    labels = [f"{m}  ·  Set {s}" for m, s in zip(rows["model"], rows["set"])]
    y = np.arange(len(rows))
    best = rows["log_loss_mean"].idxmin()
    colors = [BLUE if i == best else "#9db7cf" for i in rows.index]
    ax.hlines(y, base, rows["log_loss_mean"], color=GREY, linewidth=3, zorder=1)
    ax.scatter(rows["log_loss_mean"], y, s=190, color=colors, zorder=3)
    ax.axvline(base, color=ORANGE, linestyle="--", linewidth=2)
    ax.text(base - 0.0008, 0.15, f"baseline\n{base:.4f}", color=ORANGE, fontsize=14,
            ha="right", va="bottom", linespacing=1.4)
    for yi, v in zip(y, rows["log_loss_mean"]):
        ax.text(v - 0.0013, yi, f"{v:.4f}", va="center", ha="right", fontsize=13, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlim(0.408, base + 0.004)
    ax.set_xlabel("cross-validated log-loss  (lower is better)")
    ax.grid(axis="y", visible=False)
    title(ax, "Every model beats the baseline")

    xgb = test[test["model"] == "XGBoost"].set_index("metric")
    br = test[test["model"] == "Base rate"].set_index("metric")
    gaps = [br.loc["log_loss", "cv_mean"] - xgb.loc["log_loss", "cv_mean"],
            br.loc["log_loss", "test"] - xgb.loc["log_loss", "test"]]
    bars = ax2.bar(["cross-\nvalidation", "holdout"], gaps, width=0.52, color=[GREY, GREEN])
    for b, g in zip(bars, gaps):
        ax2.text(b.get_x() + b.get_width()/2, g + 0.0012, f"{g:.4f}", ha="center",
                 fontsize=17, color=INK, fontfamily=TITLE_FONT)
    ax2.set_ylim(0, max(gaps) * 1.32)
    ax2.set_ylabel("log-loss gain over baseline")
    ax2.grid(axis="x", visible=False)
    title(ax2, "...by the same margin")
    ax2.text(0.5, -0.19, "Raw holdout log-loss looks lower only because the\nholdout had fewer "
             "chargers (15.8% vs 18.0%).", transform=ax2.transAxes, ha="center", fontsize=13,
             color=INK, linespacing=1.5)
    fig.subplots_adjust(wspace=0.38)
    save(fig, OUT / "c_performance.png")


def fig_c2():
    """Slide 4, for the stakeholder -- fig_c without the jargon. Left: the four Set A models in plain
    words (technical name underneath), scored as % lower log loss than the baseline. Right: the
    share of tracts with a charger among the model's top 10%, against all tracts, on the
    development tracts (out of fold) and on the holdout -- from results/tract_predictions.csv."""
    comp = pd.read_csv("results/model_comparison.csv")
    base = comp.loc[comp["model"] == "Base rate", "log_loss_mean"].iloc[0]
    plain = {"XGBoost": "Decision trees that fix\neach other's mistakes",
             "Random forest": "500 decision trees,\naveraged",       # equal weights: a mean, not a vote
             "Ridge logistic + interaction": "A weighted score",
             "Single tree": "One decision tree"}
    # technical name in small grey type; none for the single tree, whose plain name already is one
    tech = {"XGBoost": "gradient boosting (XGBoost)", "Random forest": "random forest",
            "Ridge logistic + interaction": "logistic regression", "Single tree": ""}
    guess = 1 - comp.loc[comp["model"] == "Base rate", "accuracy_mean"].iloc[0]     # the 18% everyone gets
    # The reference sits at the bottom at 0%, so the gains read as distances from it.
    plain["Base rate"], tech["Base rate"] = f"Guessing {guess:.0%}\nfor every tract", "the reference"
    rows = pd.concat([comp[comp["model"] == "Base rate"], comp[comp["set"] == "A"]])
    rows = (rows.assign(gain=lambda d: 1 - d["log_loss_mean"] / base)
            .sort_values("gain").reset_index(drop=True))          # best at the top of the chart

    pred = pd.read_csv("results/tract_predictions.csv")
    groups = []
    for sample, label in (("development", "Development\n({:,} tracts)"), ("holdout", "Holdout\n({:,} unseen tracts)")):
        g = pred[pred["sample"] == sample]
        label = label.format(len(g))
        top = g[g["p_charger"] >= g["p_charger"].quantile(0.9)]
        groups.append((label, g[OUTCOME].mean(), top[OUTCOME].mean()))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left: how much better than the baseline, in plain words.
    y = np.arange(len(rows))
    best = rows["gain"].idxmax()
    ax.barh(y, rows["gain"], height=0.56, color=[BLUE if i == best else "#9db7cf" for i in rows.index])
    for yi, (m, g) in enumerate(zip(rows["model"], rows["gain"])):
        # The reference has no bar (a stub at 0% read as a tiny score): just its 0%.
        ax.text(g + 0.003, yi, f"{g:.0%}", va="center", fontsize=17, color=INK, fontfamily=TITLE_FONT)
        # Plain name with the technical name tucked under it, the pair centred on the bar. Heights in
        # row units, measured for this figure size: a 15 pt line ~0.25, an 11.5 pt line ~0.17.
        n_lines = plain[m].count("\n") + 1
        block = n_lines * 0.25 + (0.20 if tech[m] else 0)
        y_top = yi + block / 2
        ax.text(-0.006, y_top, plain[m], va="top", ha="right", fontsize=15, color=INK, linespacing=1.15)
        ax.text(-0.006, y_top - n_lines * 0.25 - 0.03, tech[m], va="top", ha="right", fontsize=11.5,
                color="#8a8d8f")
    ax.set_yticks([])
    ax.set_xlim(0, rows["gain"].max() * 1.22)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("% lower log loss than guessing")     # the reference row says what "guessing" is
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    title(ax, "All four approaches beat guessing", pad=18)

    # Right: what the ranking is worth, and that it holds on unseen tracts.
    x = np.arange(len(groups))
    wbar = 0.36
    for k, (label, all_rate, top_rate) in enumerate(groups):
        ax2.bar(k - wbar/2, all_rate, wbar, color=GREY)
        ax2.bar(k + wbar/2, top_rate, wbar, color=GREEN)
        ax2.text(k - wbar/2, all_rate + 0.012, f"{all_rate:.0%}", ha="center", fontsize=15, color=INK)
        ax2.text(k + wbar/2, top_rate + 0.012, f"{top_rate:.0%}", ha="center", fontsize=17, color=INK,
                 fontfamily=TITLE_FONT)
    ax2.set_xticks(x, [g[0] for g in groups], fontsize=13.5)
    ax2.set_ylim(0, max(g[2] for g in groups) * 1.25)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax2.set_ylabel("share of tracts with a fast charger")
    ax2.grid(axis="x", visible=False)
    ax2.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=GREEN)],
               labels=["all tracts", "model's top 10%"], loc="upper left", fontsize=13.5, ncol=2,
               handlelength=1.1, columnspacing=1.2)
    title(ax2, "The best model finds the chargers", pad=18)   # short enough to sit inside its panel

    fig.subplots_adjust(wspace=0.30, left=0.20)
    save(fig, OUT / "c2_performance_plain.png")


# ---------------------------------------------------------------- D. effect sizes

def fig_d():
    """Slide 5 -- odds ratio per interquartile shift, with 95% intervals.

    Tract area is left off (it is a control for the containment artifact, not a finding) and so is
    diesel PM (kept in the model, dropped from the slide). Density gets one row per urban class,
    because with the interaction the bare density coefficient is the rural slope only.
    """
    m, _, X, _, _, _ = inference_fits()
    b, V = m.params, m.cov_params()
    q = lambda c: X[c].quantile(0.75) - X[c].quantile(0.25)
    rows = {}

    def add(label, terms, iqr):
        w = pd.Series(0.0, index=b.index)
        w[terms] = 1.0
        est, se = float(w @ b), float(np.sqrt(w @ V @ w))
        z = est / se
        p = 2 * (1 - __import__("scipy.stats", fromlist=["norm"]).norm.cdf(abs(z)))
        rows[label] = {"or": np.exp(est * iqr), "lo": np.exp((est - 1.96*se) * iqr),
                       "hi": np.exp((est + 1.96*se) * iqr), "p": p}

    for c in ["traffic", "median_hh_income", "zero_vehicle_share", "sf_detached_share",
              "dist_highway_km"]:
        add(PRETTY[c], [c], q(c))
    dens_iqr = q("pop_density_km2")
    add("Density (rural)", ["pop_density_km2"], dens_iqr)
    add("Density (suburban)", ["pop_density_km2", "density_x_urban_class_suburban"], dens_iqr)
    add("Density (urban)", ["pop_density_km2", "density_x_urban_class_urban"], dens_iqr)

    d = pd.DataFrame(rows).T.astype(float)
    # Others sorted by size at the bottom; the three density rows grouped on top (rural first).
    dens = ["Density (urban)", "Density (suburban)", "Density (rural)"]
    rest = d.drop(dens)
    rest = rest.reindex(rest["or"].apply(lambda v: abs(np.log(v))).sort_values().index)
    d = pd.concat([rest, d.loc[dens]])
    print(d.round(3))

    fig, ax = plt.subplots(figsize=(11, 6.4))
    y = np.arange(len(d))
    sig = d["p"] < 0.05
    colors = [BLUE if s else GREY for s in sig]
    ax.hlines(y, d["lo"], d["hi"], color=colors, linewidth=3)
    ax.scatter(d["or"], y, s=170, color=colors, zorder=3)
    ax.axvline(1.0, color=INK, linewidth=1.5)
    ax.set_yticks(y, list(d.index))
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.7, 1.0, 1.5, 2.0], ["0.5x", "0.7x", "no change", "1.5x", "2x"])
    ax.minorticks_off()
    ax.set_xlabel("change in the odds per interquartile shift\n"
                  "left = less likely          right = more likely")
    ax.grid(axis="y", visible=False)
    ax.axhline(len(d) - 3.5, color=GREY, linewidth=1, linestyle="--")
    title(ax, "What predicts a fast charger")
    fig.text(0.13, -0.11, "Grey = not significant at the 5% level. "
             "Model also controls for tract area and diesel PM.", fontsize=13, color=INK)
    save(fig, OUT / "d_effect_sizes.png")


# ---------------------------------------------------------------- E. density slopes

def fig_e():
    """Slide 5 -- density behaves differently by urban class."""
    m, _, X, _, _, _ = inference_fits()
    b, V = m.params, m.cov_params()
    out = []
    for cls, terms in [("Rural", ["pop_density_km2"]),
                       ("Suburban", ["pop_density_km2", "density_x_urban_class_suburban"]),
                       ("Urban", ["pop_density_km2", "density_x_urban_class_urban"])]:
        w = pd.Series(0.0, index=b.index)
        for t in terms:
            w[t] = 1.0
        est = float(w @ b); se = float(np.sqrt(w @ V @ w))
        out.append({"cls": cls, "est": est, "lo": est - 1.96*se, "hi": est + 1.96*se})
    d = pd.DataFrame(out)

    fig, ax = plt.subplots(figsize=(9, 5.6))
    x = np.arange(len(d))
    colors = [BLUE if v > 0 else ORANGE for v in d["est"]]
    ax.vlines(x, d["lo"], d["hi"], color=colors, linewidth=4)
    ax.scatter(x, d["est"], s=230, color=colors, zorder=3)
    ax.axhline(0, color=INK, linewidth=1.5)
    for xi, r in zip(x, d.itertuples()):
        ax.text(xi + 0.14, r.est, f"{r.est:+.2f}", va="center", fontsize=16,
                color=INK, fontfamily=TITLE_FONT)
    ax.set_xticks(x, d["cls"])
    ax.set_xlim(-0.5, len(d) - 0.25)
    ax.set_ylabel("effect of density on the odds")
    ax.grid(axis="x", visible=False)
    ax.text(0.02, 0.93, "more density -> more likely", transform=ax.transAxes, fontsize=13, color=BLUE)
    ax.text(0.02, 0.06, "more density -> less likely", transform=ax.transAxes, fontsize=13, color=ORANGE)
    title(ax, "Density flips sign between urban and rural tracts")
    save(fig, OUT / "e_density_slopes.png")


# ---------------------------------------------------------------- F. the DAC story

def fig_f():
    """Slide 6 -- why the raw rate looks flat, and what shows up once you adjust."""
    m, _, X, _, a, _ = inference_fits()
    dac = a["sb535_dac"] == 1
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1, 1.25, 1]})

    # 1. raw rates
    ax = axes[0]
    rates, ns = [], []
    for mask in (~dac, dac):
        rates.append(a.loc[mask, OUTCOME].mean()); ns.append(int(mask.sum()))
    los, his = zip(*[wilson(r, n) for r, n in zip(rates, ns)])
    # Tract counts go under the bar names: written on the bars, they vanished into the grey one.
    bars = ax.bar([f"Not DAC\n{ns[0]:,} tracts", f"DAC\n{ns[1]:,} tracts"], rates, width=0.5, color=[GREY, BLUE],
                  yerr=[np.array(rates)-np.array(los), np.array(his)-np.array(rates)],
                  capsize=7, error_kw={"ecolor": INK, "lw": 1.5})
    for b, r in zip(bars, rates):
        ax.text(b.get_x()+b.get_width()/2, r+0.021, f"{r:.1%}", ha="center", fontsize=17,
                color=INK, fontfamily=TITLE_FONT)
    ax.set_ylim(0, 0.26); ax.set_ylabel("share with a charger")
    ax.grid(axis="x", visible=False)
    title(ax, "1. On its own: no gap", size=16)

    # 2. the two pulls that cancel
    ax = axes[1]
    feats = [("pop_density_km2", "Density", "fewer chargers"), ("dist_highway_km", "Highway distance", "more chargers")]
    ys, labels, vals, notes = np.arange(len(feats)), [], [], []
    for col, lab, note in feats:
        pooled = a[col].std()
        vals.append((a.loc[dac, col].mean() - a.loc[~dac, col].mean()) / pooled)
        labels.append(lab); notes.append(note)
    colors = [ORANGE if v > 0 else BLUE for v in vals]
    ax.barh(ys, vals, height=0.42, color=colors)
    ax.axvline(0, color=INK, linewidth=1.5)
    for yi, v, note in zip(ys, vals, notes):
        ax.text(v + (0.03 if v > 0 else -0.03), yi, f"pushes toward\n{note}",
                va="center", ha="left" if v > 0 else "right", fontsize=12, color=INK, linespacing=1.4)
    ax.set_yticks(ys, labels)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xlabel("how DAC tracts differ (standard deviations)")
    ax.grid(axis="y", visible=False)
    title(ax, "2. Two pulls that cancel", size=16)

    # 3. adjusted
    ax = axes[2]
    ci = m.conf_int().loc["sb535_dac"]
    orv, lo, hi = np.exp(m.params["sb535_dac"]), np.exp(ci[0]), np.exp(ci[1])
    ax.hlines(0, lo, hi, color=BLUE, linewidth=4)
    ax.scatter([orv], [0], s=260, color=BLUE, zorder=3)
    ax.axvline(1.0, color=INK, linewidth=1.5)
    ax.text(orv, 0.42, f"{orv:.2f}x", ha="center", fontsize=22, color=INK, fontfamily=TITLE_FONT)
    ax.text(1.015, -0.52, "no difference", ha="left", fontsize=12, color=INK)   # beside the line, not across it
    ax.set_xlim(0.6, 1.25); ax.set_ylim(-0.8, 0.9)
    ax.set_yticks([])
    ax.set_xlabel("odds ratio, fully adjusted", fontsize=14)
    ax.grid(axis="y", visible=False)
    title(ax, "3. Adjusted: 17% lower odds", size=16)
    # p-values read from the Part 2 results, not typed in: the old Bonferroni figure (0.48) predated
    # the switch to robust standard errors, while the report's Table 4 has 0.449.
    mt = pd.read_csv("results/multiple_testing.csv", index_col=0).loc["sb535_dac"]
    assert mt["sig_bh"] == "*" and pd.isna(mt["sig_bonf"]), "the footnote's survives / does not survive is out of date"
    fig.text(0.5, -0.12, "Adjusted for density, highway distance, housing type and income.   "
             f"p = {mt['p']:.3f} with robust SEs — one of our weakest significant results.\nSurvives a "
             f"Benjamini-Hochberg correction ({mt['p_bh']:.3f}); does not survive Bonferroni ({mt['p_bonf']:.2f}).",
             ha="center", fontsize=13, color=ORANGE, linespacing=1.5)
    fig.subplots_adjust(wspace=0.52)
    save(fig, OUT / "f_dac_cancellation.png")


# ---------------------------------------------------------------- G. dev vs holdout

def fig_g():
    """Slide 7 -- the estimates agree; only the error bars grew."""
    md, mh, _, _, _, _ = inference_fits()
    keep = [c for c in md.params.index if c != "const"]
    d = pd.DataFrame({"dev": md.params[keep], "hold": mh.params[keep],
                      "se_dev": md.bse[keep], "se_hold": mh.bse[keep]})
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    lim = 1.15 * max(d[["dev", "hold"]].abs().max())
    ax.plot([-lim, lim], [-lim, lim], color=GREY, linewidth=2, zorder=1)
    ax.errorbar(d["dev"], d["hold"], yerr=1.96*d["se_hold"], xerr=1.96*d["se_dev"],
                fmt="o", ms=10, color=BLUE, ecolor="#b9cde8", elinewidth=2, capsize=0, zorder=3)
    ax.axhline(0, color=INK, linewidth=1); ax.axvline(0, color=INK, linewidth=1)
    for name, dx in [("sf_detached_share", 10), ("dist_highway_km", 10),
                     ("urban_class_urban", -12), ("no_household", 10)]:
        if name in d.index:
            r = d.loc[name]
            ax.annotate(PRETTY.get(name, name), (r["dev"], r["hold"]), textcoords="offset points",
                        xytext=(dx, 9), fontsize=12, color=INK,
                        ha="right" if dx < 0 else "left")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("coefficient, development (7,285 tracts)")
    ax.set_ylabel("coefficient, holdout (1,821 tracts)")
    ax.text(0.03, 0.94, "points on the line = same estimate\nbars twice as wide = less certainty",
            transform=ax.transAxes, fontsize=13, color=INK, linespacing=1.6)
    title(ax, "Nothing moved. Precision fell.")
    save(fig, OUT / "g_dev_vs_holdout.png")


# ---------------------------------------------------------------- H. the shortlist map

def fig_h():
    """Recommendation 1 -- rank tracts, subtract what exists, hand reviewers the mismatches.

    Reads results/tract_predictions.csv, written by models/candidate_gaps.ipynb: every tract's
    out-of-sample probability from the Part 1 model (out-of-fold for development tracts, the final
    model for the holdout), and the candidate gaps -- top 10% of probability, no charger today.
    """
    import geopandas as gpd
    from matplotlib.patches import Patch, Rectangle
    pred = pd.read_csv("results/tract_predictions.csv", dtype={"GEOID": str})
    tracts = gpd.read_file("data/raw/tl_2024_06_tract.zip", columns=["GEOID"]).to_crs(3310)
    tracts = tracts.merge(pred[["GEOID", OUTCOME, "gap"]], on="GEOID", how="left")
    gap = tracts["gap"].eq(True)                 # the 23 tracts not in the dataset are NaN: not gaps
    charger = tracts[OUTCOME] == 1
    other = (tracts[OUTCOME] == 0) & ~gap
    light_green = "#9fcf9f"    # chargers step back so the orange carries the slide

    fig = plt.figure(figsize=(13, 7.6))
    ax = fig.add_axes([0.0, 0.06, 0.47, 0.82])
    # Two zooms of about the same shape, stacked and pulled left against the state map (anchor "W").
    insets = {"Bay Area": ((-122.75, 37.15, -121.55, 38.05), fig.add_axes([0.47, 0.485, 0.53, 0.395])),
              "Greater Los Angeles": ((-118.75, 33.6, -117.55, 34.35), fig.add_axes([0.47, 0.075, 0.53, 0.37]))}
    for _, inset in insets.values():
        inset.set_anchor("W")
    for a, lw in [(ax, 0.0)] + [(i, 0.15) for _, i in insets.values()]:
        tracts[tracts[OUTCOME].isna()].plot(ax=a, color="white", edgecolor=GREY, linewidth=lw)
        tracts[other].plot(ax=a, color=GREY, edgecolor="white", linewidth=lw)
        tracts[charger].plot(ax=a, color=light_green, edgecolor="white", linewidth=lw)
        tracts[gap].plot(ax=a, color=ORANGE, edgecolor="white", linewidth=lw)
        a.set_axis_off()
    for name, ((lon0, lat0, lon1, lat1), inset) in insets.items():
        x0, y0, x1, y1 = gpd.GeoSeries(gpd.points_from_xy([lon0, lon1], [lat0, lat1]),
                                       crs=4326).to_crs(3310).total_bounds
        inset.set_xlim(x0, x1); inset.set_ylim(y0, y1)
        inset.text(0.5, -0.06, name, transform=inset.transAxes, ha="center", fontsize=15, color=INK)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=INK, linewidth=1.3))

    n_gap, n_charger, n_other = int(gap.sum()), int(charger.sum()), int(other.sum())
    top = pred[pred["top"]]
    fig.legend(handles=[Patch(color=ORANGE, label=f"Candidate gap ({n_gap:,} tracts)"),
                        Patch(color=light_green, label=f"Has a DC fast charger ({n_charger:,})"),
                        Patch(color=GREY, label=f"Other tracts ({n_other:,})")],
               loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=3, fontsize=15,
               handlelength=1.4, handleheight=1.1, columnspacing=2.2)
    title(fig, f"The shortlist: {n_gap} tracts where the market points, but no charger yet",
          size=21, x=0.02, y=1.0, ha="left")
    fig.text(0.02, 0.925, f"In the model's top 10%, but no fast charger today.  Across that top 10%, "
             f"{top[OUTCOME].mean():.0%} already have one (vs {pred[OUTCOME].mean():.0%} statewide).",
             fontsize=15, color=INK)
    save(fig, OUT / "h_candidate_gaps.png")


# ---------------------------------------------------------------- I. how strong is the DAC evidence

def fig_i():
    """Slide 6, under fig_f -- why the DAC result is "suggestive": same direction everywhere, but
    it clears only some of the bars we set. Odds ratios from the Part 2 fits (robust SEs), the
    percentile bootstrap (results/bootstrap_ci.csv) and the multiple-testing table."""
    md, mh, _, _, _, _ = inference_fits()
    boot = pd.read_csv("results/bootstrap_ci.csv", index_col=0).loc["sb535_dac"]
    mt = pd.read_csv("results/multiple_testing.csv", index_col=0).loc["sb535_dac"]
    ci_dev, ci_hold = md.conf_int().loc["sb535_dac"], mh.conf_int().loc["sb535_dac"]
    rows = [("Development · robust SE", md.params["sb535_dac"], ci_dev[0], ci_dev[1]),
            ("Development · bootstrap", boot["coef"], boot["pct_lo"], boot["pct_hi"]),
            (f"Holdout · {int(mh.nobs):,} tracts", mh.params["sb535_dac"], ci_hold[0], ci_hold[1])]
    p_hold = mh.pvalues["sb535_dac"]
    checks = [("Significant at 5%", f"p = {mt['p']:.3f}", mt["p"] < 0.05),
              ("Bootstrap interval excludes 1", f"[{np.exp(boot['pct_lo']):.2f}, {np.exp(boot['pct_hi']):.2f}]",
               boot["pct_hi"] < 0),
              ("Benjamini-Hochberg", f"p = {mt['p_bh']:.3f}", mt["p_bh"] < 0.05),
              ("Bonferroni", f"p = {mt['p_bonf']:.2f}", mt["p_bonf"] < 0.05),
              ("Holdout", f"p = {p_hold:.2f}", p_hold < 0.05)]

    fig = plt.figure(figsize=(15, 4.6))
    ax = fig.add_axes([0.17, 0.17, 0.40, 0.66])
    ys = np.arange(len(rows))[::-1]
    for y, (label, b, lo, hi) in zip(ys, rows):
        color = BLUE if hi < 0 else "#9db0c8"        # pale when the interval reaches "no difference"
        ax.hlines(y, np.exp(lo), np.exp(hi), color=color, linewidth=4)
        ax.scatter([np.exp(b)], [y], s=200, color=color, zorder=3)
        # above the point: beside the interval it would sit on the "no difference" line
        ax.text(np.exp(b), y + 0.22, f"{np.exp(b):.2f}x", ha="center", va="bottom", fontsize=15,
                color=INK, fontfamily=TITLE_FONT)
    ax.axvline(1.0, color=INK, linewidth=1.5)
    ax.text(1.015, len(rows) - 0.45, "no difference", ha="left", fontsize=12, color=INK)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(0.55, 1.45); ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlabel("odds ratio for a DAC tract, 95% interval")
    ax.grid(axis="y", visible=False)
    title(ax, "Every estimate points the same way…", size=17)

    # The scorecard: one line per bar the result has to clear. ✓ / ✗ from DejaVu Sans, which
    # matplotlib ships; the body font has no such glyphs.
    x0, y_top, step = 0.64, 0.74, 0.135
    fig.text(x0, 0.86, f"…but it clears only {sum(c[2] for c in checks)} of {len(checks)} bars",
             fontfamily=TITLE_FONT, fontsize=17, color=INK)
    for k, (name, value, passed) in enumerate(checks):
        y = y_top - k * step
        fig.text(x0, y, "✓" if passed else "✗", fontfamily="DejaVu Sans", fontsize=19,
                 color=BLUE if passed else ORANGE, va="center", fontweight="bold")
        fig.text(x0 + 0.03, y, name, fontsize=15, color=INK, va="center")
        fig.text(x0 + 0.345, y, value, fontsize=15, color=INK, va="center", ha="right")
    save(fig, OUT / "i_dac_evidence.png")


# ---------------------------------------------------------------- J. limitations

def fig_j():
    """Slide 7 -- what the results can say and what they cannot, as two columns of cards in the
    style of fig_a. The numbers on the cards are read from the results, not typed in:
    the log-loss gain over the base rate (results/test_scores.csv), the candidate gaps
    (results/tract_predictions.csv) and the Part 2 fits."""
    md, mh, _, _, _, _ = inference_fits()
    slopes = [c for c in md.params.index if c != "const"]

    sc = pd.read_csv("results/test_scores.csv").set_index(["model", "metric"])
    gain = [1 - sc.loc[("XGBoost", "log_loss"), col] / sc.loc[("Base rate", "log_loss"), col]
            for col in ("cv_mean", "test")]
    n_gap = int(pd.read_csv("results/tract_predictions.csv")["gap"].sum())
    dac_drop = 1 - np.exp(md.params["sb535_dac"])

    # The "can say" cards make two claims the fits must keep backing up.
    drivers = ["sf_detached_share", "dist_highway_km", "traffic"]
    assert (mh.pvalues[drivers] < 0.05).all(), "a named driver is no longer significant on the holdout"
    z = ((mh.params - md.params) / np.sqrt(mh.bse**2 + md.bse**2))[slopes]
    assert z.abs().max() < 1.96, "a coefficient now differs significantly between the two samples"

    # One line per card, eight words at most: the headings carry the message, the detail is said aloud.
    can = [
        ("Rank tracts better than the baseline",
         f"{100 * min(gain):.0f}–{max(gain):.0%} lower log loss, confirmed on the holdout"),
        ("Build a shortlist for review", f"{n_gap} tracts with high scores and no charger"),
        ("Name what goes with chargers", "Housing type, highway access, traffic"),
        ("Flag a possible DAC deficit", f"{dac_drop:.0%} lower odds: suggestive, not settled"),
    ]
    cannot = [  # the first one is the card the slide turns on
        ("Where the market should be", "It learns the market's past choices, biases included"),
        ("Why chargers are where they are",      # confounding, said aloud rather than written
         "Gas stations, land, grid capacity: unobserved"),
        ("That income doesn't matter", "No signal is not proof of no effect"),
        ("The effect of area or pollution", "Bigger tracts win by default; pollution tracks traffic"),
    ]

    fig, ax = plt.subplots(figsize=(13, 6.0))
    w, h, gap_x, gap_y = 1.0, 0.24, 0.07, 0.045
    top = 4 * h + 3 * gap_y
    for col, (header, cards, accent) in enumerate([("What our results can say", can, BLUE),
                                                   ("What they cannot say", cannot, ORANGE)]):
        x = col * (w + gap_x)
        ax.text(x + 0.01, top + 0.075, header, ha="left", va="center", fontsize=21,
                fontfamily=TITLE_FONT, color=INK)
        ax.plot([x + 0.01, x + w], [top + 0.025] * 2, color=accent, linewidth=3, solid_capstyle="butt")
        for k, (head, body) in enumerate(cards):
            y = top - (k + 1) * h - k * gap_y
            # The key card gets an orange border only: a filled orange card would borrow the colour
            # that means "candidate gap" on the slide 8 map.
            hot = col == 1 and k == 0
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.018",
                                        facecolor="#efeeea", edgecolor=ORANGE if hot else GREY,
                                        linewidth=3.5 if hot else 1.2))
            fg = INK
            ax.text(x + 0.04, y + h * 0.65, head, ha="left", va="center", fontsize=17,
                    fontfamily=TITLE_FONT, color=fg)
            ax.text(x + 0.04, y + h * 0.30, body, ha="left", va="center", fontsize=14, color=fg)

    ax.set_xlim(-0.02, 2 * w + gap_x + 0.02)
    ax.set_ylim(-0.03, top + 0.13)
    ax.axis("off")
    save(fig, OUT / "j_limitations.png")


FIGURES = {"fig_a": fig_a, "fig_b": fig_b, "fig_c": fig_c, "fig_c2": fig_c2, "fig_d": fig_d,
           "fig_e": fig_e, "fig_f": fig_f, "fig_g": fig_g, "fig_h": fig_h, "fig_i": fig_i,
           "fig_j": fig_j}

if __name__ == "__main__":
    apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:] or list(FIGURES)
    for name in wanted:
        print(name)
        FIGURES[name]()
