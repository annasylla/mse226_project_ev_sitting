"""
MS&E 226 project -- missing-value handling, fit on the training set only.

Part 1 fits the imputer on data/processed/train.csv and writes the constants to
data/processed/impute_params.json.  Part 2 loads that file and applies it to the
holdout unchanged, so no statistic is ever computed from test data:

    from impute import fit_imputer, load_params, apply_imputer

    params = fit_imputer(train)                  # Part 1, once
    params.save()
    test_ready = apply_imputer(test, load_params())   # Part 2

Two rules this file exists to enforce:
  1. The fill values come from train and only from train.
  2. The outcome never enters the fill values -- has_dcfc is not read here.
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
    """Mark the two kinds of tract whose values are missing for a reason worth keeping."""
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
    """Column medians from the training set. Medians, not means: these columns are skewed."""
    missing_cols = [c for c in IMPUTE_COLS if c not in train.columns]
    if missing_cols:
        raise KeyError(f"not in the training data: {missing_cols}")
    return ImputeParams(medians={c: float(train[c].median()) for c in IMPUTE_COLS},
                        n_fit_rows=int(len(train) if n_fit_rows is None else n_fit_rows))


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
    out = add_flags(df)
    out[IMPUTE_COLS] = out[IMPUTE_COLS].fillna(value=params.medians)
    still_missing = [c for c in out.columns if c != "has_dcfc" and out[c].isna().any()]
    if still_missing:
        raise ValueError(f"missing values remain in columns we did not plan for: {still_missing}")
    return out
