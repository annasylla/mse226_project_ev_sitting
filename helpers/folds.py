"""
MS&E 226 project -- cross-validation folds for the development set.

Run once, after split_dataset.py:  python helpers/folds.py

Writes data/processed/folds.csv, one row per development tract: GEOID -> fold.
Every model, every feature set and the baseline read that one file, so all
comparisons run on identical splits by construction rather than by convention.

    from folds import cv_splits, load_folds

    for k, (tr_idx, va_idx) in enumerate(cv_splits(train)):
        tr, va = impute_fold(train.iloc[tr_idx], train.iloc[va_idx])
        ...

Why a lookup file and not a column added to train.csv: train.csv stays exactly as
build_dataset.py wrote it, and a second copy of the data cannot drift out of sync
with the first.

The folds are stratified on has_dcfc so each one carries roughly the 18.0% base
rate -- with 5 folds and an 18% positive rate, an unstratified split leaves the
rarer class noticeably uneven across folds. Stratifying looks at the outcome only
to decide which pile a row lands in; it tells no model anything, so it does not
leak. The holdout has no folds: it is not touched until Part 2.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 226          # same seed as the train/test split
K = 5
OUTCOME = "has_dcfc"
ROOT = Path(__file__).resolve().parents[1]     # repo root, whatever folder this is run from
TRAIN_FILE = ROOT / "data/processed/train.csv"
FOLDS_FILE = ROOT / "data/processed/folds.csv"


def assign_folds(train, k=K, seed=SEED):
    """Stratified fold id per row, in the order the rows are given.

    Shuffle the rows of each outcome class, then deal them round-robin into k folds.
    That keeps the class balance even and the fold sizes within one row of each other.
    """
    rng = np.random.default_rng(seed)
    fold = np.empty(len(train), dtype=int)
    for y in (0, 1):
        idx = np.flatnonzero((train[OUTCOME] == y).to_numpy())
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold


def load_folds(train, path=FOLDS_FILE):
    """Fold ids for the rows of `train`, matched on GEOID rather than row order."""
    saved = pd.read_csv(path, dtype={"GEOID": str}).set_index("GEOID")["fold"]
    fold = train["GEOID"].map(saved)
    if fold.isna().any():
        missing = train.loc[fold.isna(), "GEOID"].tolist()[:5]
        raise KeyError(f"{int(fold.isna().sum())} tracts have no saved fold, e.g. {missing}. "
                       "folds.csv covers the development set only -- the holdout has no folds.")
    return fold.to_numpy(dtype=int)


def cv_splits(train, path=FOLDS_FILE):
    """Yield (train_idx, valid_idx) positional index arrays, fold 0 first."""
    fold = load_folds(train, path)
    for k in range(fold.max() + 1):
        yield np.flatnonzero(fold != k), np.flatnonzero(fold == k)


def main():
    if FOLDS_FILE.exists():
        sys.exit(f"{FOLDS_FILE} already exists: the folds are drawn only once. "
                 "Re-carving them would make every result computed so far incomparable.")

    train = pd.read_csv(TRAIN_FILE, dtype={"GEOID": str, "county_fips": str})
    train = train.sort_values("GEOID")        # sorted so the assignment depends only on SEED
    fold = assign_folds(train)

    pd.DataFrame({"GEOID": train["GEOID"].to_numpy(), "fold": fold}).to_csv(FOLDS_FILE, index=False)

    log = {"seed": SEED, "k": K, "stratified_on": OUTCOME, "n_dev": len(train),
           "base_rate": round(float(train[OUTCOME].mean()), 6),
           "folds": [{"fold": k, "n": int((fold == k).sum()),
                      "rate": round(float(train.loc[fold == k, OUTCOME].mean()), 6)}
                     for k in range(K)]}
    (ROOT / "data/processed/folds_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
