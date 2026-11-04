"""
MS&E 226 project -- one shared way to score a model in cross-validation.

Every model is scored the same way: the shared folds from folds.py, the imputer refit
inside each fold, and the same metrics. A model is any function that takes the
training fold and the validation fold (both imputed DataFrames) and returns P(has_dcfc = 1)
for each row of the validation fold:

    from evaluate import cross_validate, summarize, sklearn_model, base_rate
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    logit = sklearn_model(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))
    results = pd.concat([cross_validate(base_rate, train, "base rate"),
                         cross_validate(logit, train, "logit, all features")])
    summarize(results)

The primary metric is log-loss, agreed before any model was compared: it is the loss
logistic regression minimises and it judges the probabilities themselves, not only their
ranking. The others are reported alongside it. Accuracy is there for reference only --
always predicting "no charger" already scores about 0.82.

Base-rate scores on these folds, the bar every model has to clear:
log-loss 0.4715, Brier 0.1477, ROC AUC 0.500, PR AUC 0.180, accuracy 0.820.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score)

from folds import cv_splits
from impute import impute_fold

OUTCOME = "has_dcfc"
PRIMARY = "log_loss"

# Identifiers, not covariates: never fed to a model.
ID_COLS = ["GEOID", "county_fips", "county_name"]

# Text columns, one-hot encoded by design_matrices(). ruca_primary is left numeric on purpose:
# whether to treat its codes as ordered or as categories is a modelling choice, not a default.
CAT_COLS = ["urban_class", "region"]

# The two feature sets Part 1 requires. Set B is nested inside Set A.
#
# Set A -- everything we have. acs_pop and housing_units are deliberately left out: they are
# exactly pop_density_km2 * land_km2 and housing_density_km2 * land_km2, so after the log
# transform they are an exact linear dependency and the design matrix loses rank. Nothing is
# lost by dropping them -- any two of {count, density, area} determine the third.
#
# Set B -- one variable per group of near-duplicates, so every coefficient can be read on its
# own. Dropped against Set A: housing_density_km2 (0.96 with pop_density_km2), renter_share
# (-0.82 with sf_detached_share), education (-0.65 with income, 0.62 with sb535_dac),
# pm25 (entangled with diesel_pm), region and ruca_primary (urban_class covers the gradient).
# sb535_dac stays despite a near-zero marginal association: it is the stakeholder's variable,
# and Set B is the first specification that holds density and road access fixed, which is the
# only condition under which a DAC effect could appear.
#
# Both sets carry land_km2, because has_dcfc = 1 when a tract *contains* a charger and larger
# tracts have more room to contain one; without it the A-vs-B gap is partly polygon size.
# Both carry the two imputation flags, so the comparison is about covariates, not bookkeeping.
FEATURE_SETS = {
    "A": ["pop_density_km2", "housing_density_km2", "land_km2", "diesel_pm", "pm25", "traffic",
          "median_hh_income", "education", "sb535_dac", "zero_vehicle_share", "renter_share",
          "sf_detached_share", "dist_highway_km", "dist_substation_km", "urban_class", "region",
          "ruca_primary", "no_household", "income_suppressed"],
    "B": ["pop_density_km2", "land_km2", "diesel_pm", "traffic", "median_hh_income", "sb535_dac",
          "zero_vehicle_share", "sf_detached_share", "dist_highway_km", "urban_class",
          "no_household", "income_suppressed"],
}

# Lower is better for the losses, higher for the rest; summarize() needs this to rank.
LOWER_IS_BETTER = {"log_loss": True, "brier": True, "roc_auc": False, "pr_auc": False,
                   "accuracy": False}


def score(y, p, threshold=0.5):
    """All the metrics for one set of predicted probabilities."""
    return {"log_loss": log_loss(y, p, labels=[0, 1]),
            "brier": brier_score_loss(y, p),
            "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p),
            "accuracy": accuracy_score(y, p > threshold)}


def cross_validate(fit_predict, train, name="model"):
    """Score `fit_predict` on each of the 5 shared folds. One row per fold.

    The imputer is refit on each training fold (impute_fold), so the validation fold never
    contributes to its own fill values. `fit_predict` sees imputed frames that still carry
    the ID columns and the outcome; design_matrices() strips them.
    """
    rows = []
    for k, (tr_idx, va_idx) in enumerate(cv_splits(train)):
        tr, va = impute_fold(train.iloc[tr_idx], train.iloc[va_idx])
        p = np.asarray(fit_predict(tr, va), dtype=float)
        if p.shape != (len(va),) or np.isnan(p).any() or (p < 0).any() or (p > 1).any():
            raise ValueError(f"{name}, fold {k}: expected {len(va)} probabilities in [0, 1], "
                             f"got shape {p.shape}, range [{np.nanmin(p):.3g}, {np.nanmax(p):.3g}]")
        rows.append({"model": name, "fold": k, **score(va[OUTCOME].to_numpy(), p)})
    return pd.DataFrame(rows)


def summarize(results):
    """Mean and standard deviation across folds per model, best primary metric first.

    Look at the std before calling one model better than another: a gap smaller than the
    fold-to-fold spread is not much of a gap.
    """
    metrics = list(LOWER_IS_BETTER)
    out = results.groupby("model")[metrics].agg(["mean", "std"])
    return out.sort_values((PRIMARY, "mean"), ascending=LOWER_IS_BETTER[PRIMARY]).round(4)


def base_rate(tr, va):
    """The baseline: predict the training fold's share of tracts with a charger, for everyone."""
    return np.full(len(va), tr[OUTCOME].mean())


def design_matrices(tr, va, features=None):
    """Numeric X for the training and validation folds, with identical columns.

    features -- the covariates to keep (default: everything except IDs and the outcome).
    Categories come from the training fold only; each text column drops its first level as
    the reference, and a level the training fold never saw becomes that reference too.
    """
    if features is None:
        features = [c for c in tr.columns if c not in ID_COLS + [OUTCOME]]
    cats = [c for c in CAT_COLS if c in features]
    levels = {c: sorted(tr[c].unique()) for c in cats}

    def encode(df):
        X = df[features].copy()
        for c in cats:
            X[c] = pd.Categorical(X[c], categories=levels[c])
        return pd.get_dummies(X, columns=cats, drop_first=True, dtype=float)

    return encode(tr), encode(va)


def sklearn_model(estimator, features=None):
    """Wrap any scikit-learn classifier with predict_proba as a fit_predict function.

    The estimator is cloned in every fold, so nothing fit on one fold carries into the next.
    """
    def fit_predict(tr, va):
        X_tr, X_va = design_matrices(tr, va, features)
        model = clone(estimator).fit(X_tr, tr[OUTCOME])
        return model.predict_proba(X_va)[:, 1]
    return fit_predict


def cross_validate_sets(estimator, train, name, sets=("A", "B")):
    """Score one scikit-learn estimator on every feature set. Part 1 requires both.

    Results come back labelled "<name> [A]" and "<name> [B]", so summarize() lays them out as
    the single comparison table the handout asks for. Prefer this over calling sklearn_model
    directly: design_matrices defaults to every column, which silently makes the two sets
    identical and is the easiest mistake to make here.
    """
    unknown = [s for s in sets if s not in FEATURE_SETS]
    if unknown:
        raise KeyError(f"unknown feature set(s) {unknown}; have {sorted(FEATURE_SETS)}")
    return pd.concat([cross_validate(sklearn_model(estimator, FEATURE_SETS[s]), train, f"{name} [{s}]")
                      for s in sets], ignore_index=True)
