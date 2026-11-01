"""
MS&E 226 project -- missing-value handling, fit on the training set only.

Nothing here modifies the data you pass it. Every function returns a new frame; the
CSVs in data/processed/ are never written to.

There are two separate places an imputer gets fit, and they need different scopes.

1. Inside cross-validation, for model selection. Refit on each training fold, so the
   held-out fold contributes nothing to its own fill values:

       for tr_idx, va_idx in folds:
           tr, va = impute_fold(X.iloc[tr_idx], X.iloc[va_idx])

2. Once, on the whole training set, for the final model applied to the holdout. At that
   point the full training set *is* the training data, so this is the correct scope:

       params = fit_imputer(train); params.save()        # Part 1, once
       test_ready = apply_imputer(test, load_params())   # Part 2, computes nothing

The saved data/processed/impute_params.json is for case 2 only. Do not use it inside a
cross-validation loop -- its medians have seen every fold.

Three rules this file exists to enforce:
  1. Fill values come from training data only, at whatever scope is current.
  2. The outcome never enters the fill values -- has_dcfc is not read here.
  3. The caller's frame is never mutated.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

PARAMS_FILE = Path("data/processed/impute_params.json")

# The seven columns that carry missing values in train. Listed explicitly rather than
# detected at run time: a column that is complete in train but missing in the holdout
# must raise, not be silently filled with something we never agreed on.
IMPUTE_COLS = ["median_hh_income", "zero_vehicle_share", "renter_share",
               "sf_detached_share", "education", "traffic", "diesel_pm"]

# Flags added alongside the fills. Both are computed from the row itself, not from any
# training statistic, so adding them to the holdout leaks nothing.
FLAG_COLS = ["no_household", "income_suppressed"]


def add_flags(df):
    """Mark the two kinds of tract whose values are missing for a reason worth keeping.

    Both flags read only the row itself, never a training statistic, so they are identical
    whether computed on a fold, the full training set or the holdout.
    """
    out = df.copy()
    out["no_household"] = (out["housing_units"] == 0).astype(int)
    out["income_suppressed"] = (out["median_hh_income"].isna() & (out["housing_units"] > 0)).astype(int)
    return out


@dataclass
class ImputeParams:
    """The fill value for each column, plus a note on where they came from."""
    medians: dict
    fit_on: str = "data/processed/train.csv"
    n_fit_rows: int = field(default=0)

    def save(self, path=PARAMS_FILE):
        Path(path).write_text(json.dumps(
            {"fit_on": self.fit_on, "n_fit_rows": self.n_fit_rows, "medians": self.medians}, indent=2))
        return path


def fit_imputer(train, n_fit_rows=None):
    """Column medians from whatever rows you pass. Medians, not means: these columns are skewed.

    Pass the whole training set for the final model, or a single training fold inside
    cross-validation. The function does not know or care which -- keeping the scope right
    is the caller's job, which is what impute_fold() is for.
    """
    missing_cols = [c for c in IMPUTE_COLS if c not in train.columns]
    if missing_cols:
        raise KeyError(f"not in the training data: {missing_cols}")
    medians = {c: float(train[c].median()) for c in IMPUTE_COLS}
    all_nan = [c for c, v in medians.items() if pd.isna(v)]
    if all_nan:
        raise ValueError(f"no non-missing values to take a median from, in: {all_nan}")
    return ImputeParams(medians=medians,
                        n_fit_rows=int(len(train) if n_fit_rows is None else n_fit_rows))


def impute_fold(train_fold, valid_fold):
    """Fit on the training fold, apply to both. Use this inside cross-validation.

    The validation fold never contributes to its own fill values, so a CV score computed
    this way is not inflated by the imputation. Returns two new frames; the inputs are
    left alone.
    """
    params = fit_imputer(train_fold)
    return apply_imputer(train_fold, params), apply_imputer(valid_fold, params)


def load_params(path=PARAMS_FILE):
    d = json.loads(Path(path).read_text())
    return ImputeParams(medians=d["medians"], fit_on=d["fit_on"], n_fit_rows=d["n_fit_rows"])


def apply_imputer(df, params):
    """Add the flags, then fill the seven columns with the stored training medians.

    Raises if a column outside IMPUTE_COLS turns up missing: that means the holdout has a
    gap train did not have, and we decide what to do about it deliberately rather than here.
    """
    if set(params.medians) != set(IMPUTE_COLS):
        raise ValueError(f"params cover {sorted(params.medians)}, expected {sorted(IMPUTE_COLS)}")
    out = add_flags(df)                                   # add_flags already copied
    out[IMPUTE_COLS] = out[IMPUTE_COLS].fillna(value=params.medians)
    still_missing = [c for c in out.columns if c != "has_dcfc" and out[c].isna().any()]
    if still_missing:
        raise ValueError(f"missing values remain in columns we did not plan for: {still_missing}")
    return out
