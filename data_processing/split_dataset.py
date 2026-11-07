"""
MS&E 226 project -- random 80/20 split of the tract dataset into train and test (holdout).
Run once, after build_dataset.py:  python data_processing/split_dataset.py
"""
import json
import sys
from pathlib import Path
import pandas as pd

SEED = 226
TEST_FRAC = 0.20
ROOT = Path(__file__).resolve().parents[1]     # repo root, whatever folder this is run from
DATA = ROOT / "data"
TEST_FILE = DATA / "holdout/test.csv"

if TEST_FILE.exists():
    sys.exit(f"{TEST_FILE} already exists: the holdout is drawn only once.")

df = pd.read_csv(DATA / "processed/ca_tracts_dataset.csv", dtype={"GEOID": str, "county_fips": str})
df = df.drop_duplicates("GEOID").sort_values("GEOID")     # sorted so the split depends only on SEED

test = df.sample(frac=TEST_FRAC, random_state=SEED)
train = df.drop(test.index)

TEST_FILE.parent.mkdir(exist_ok=True)
train.to_csv(DATA / "processed/train.csv", index=False)
test.to_csv(TEST_FILE, index=False)

log = {"seed": SEED, "test_frac": TEST_FRAC, "n_total": len(df), "n_train": len(train), "n_test": len(test)}
(DATA / "processed/split_log.json").write_text(json.dumps(log, indent=2))
print(log)
