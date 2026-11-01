# MS&E 226 — Predicting EV charger siting in California

One row = one California census tract (2020 boundaries, 11-digit GEOID).
Outcome `has_dcfc` = 1 if the tract contains at least one open, public DC fast charging station (AFDC).

## Setup

Requires Python 3.9 or later (geopandas 1.x).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Build the dataset

1. Download the manual files below into `data/raw/` (keep the zips zipped).
2. Set both API keys in the terminal (free; never put them in the code):
   `export NREL_API_KEY=...` ([signup](https://developer.nlr.gov/signup/)) and
   `export CENSUS_API_KEY=...` ([signup](https://api.census.gov/data/key_signup.html)).
   They are only needed on the first run: the downloads are then cached in `data/raw/`.
3. Run `python build_dataset.py`. Output: `data/processed/ca_tracts_dataset.csv` and `data/processed/build_log.json`.

ACS, AFDC and OpenStreetMap substations are downloaded by the script on the first run and cached in `data/raw/`.
These cached files and the processed dataset are committed, so a fresh clone can rebuild without API keys.

## Train / test split

Run `python split_dataset.py` once, after the build: a random 80/20 split of the tracts (seed 226).
Output: `data/processed/train.csv`, `data/holdout/test.csv` (not tracked by git) and `data/processed/split_log.json`.
The same seed and dataset always give the same split, so a teammate can regenerate the identical test set.
The script refuses to overwrite an existing test set.

## Data exploration

`data_exploration.ipynb` reads `data/processed/train.csv` only (questions (b) and (c): associations with the outcome and correlations among covariates).

## Cross-validation folds

`folds.py` assigns each development tract to one of 5 folds, stratified on `has_dcfc`, seed 226. Run
it once after `split_dataset.py`; it refuses to overwrite an existing `data/processed/folds.csv`,
because re-carving the folds would make every result computed so far incomparable.

Every model, every feature set and the baseline read that same file, so all comparisons use identical
splits by construction:

```python
from folds import cv_splits
for train_idx, valid_idx in cv_splits(train):
    ...
```

Folds are matched on `GEOID`, not row order. The holdout has no folds.

## Data sources

| # | Source | File in `data/raw/` | Download | Variables |
|---|---|---|---|---|
| 1 | OEHHA – CalEnviroScreen 5.0 | `calenviroscreen50.csv` | [data.ca.gov](https://data.ca.gov/dataset/calenviroscreen-5-0) | Diesel PM, PM2.5, traffic, education, region, population |
| 2 | CalEPA – SB 535 DAC 2026 | `sb535_dac_2026.csv` | [data.ca.gov](https://data.ca.gov/dataset/sb-535-disadvantaged-communities-2026) | DAC flag |
| 3 | US Census – ACS 5-year 2020–2024 | `acs5_2020_2024_ca_tracts.csv` (script, key required) | api.census.gov | Income, tenure, housing type, vehicles, population |
| 4 | NREL – AFDC | `afdc_ca_dcfc_public_open.csv` (script, key required) | [AFDC](https://afdc.energy.gov/stations) | Outcome `has_dcfc` |
| 5 | US Census – TIGER/Line 2024 tracts | `tl_2024_06_tract.zip` | [link](https://www2.census.gov/geo/tiger/TIGER2024/TRACT/tl_2024_06_tract.zip) | Tract polygons, land area |
| 6 | US Census – TIGER/Line 2024 primary roads | `tl_2024_us_primaryroads.zip` | [link](https://www2.census.gov/geo/tiger/TIGER2024/PRIMARYROADS/tl_2024_us_primaryroads.zip) | Distance to highway |
| 7 | US Census – 2020 Centers of Population | `CenPop2020_Mean_TR06.txt` | [link](https://www2.census.gov/geo/docs/reference/cenpop2020/tract/CenPop2020_Mean_TR06.txt) | Starting point for distances |
| 8 | USDA ERS – RUCA 2020 | `RUCA-codes-2020-tract.csv` | [link](https://ers.usda.gov/sites/default/files/_laserfiche/DataFiles/53241/RUCA-codes-2020-tract.csv) | Urban / suburban / rural |
| 9 | OpenStreetMap – substations (ODbL) | `osm_substations_ca.json` (script) | Overpass API | Distance to substation |

## Repo rules

- Raw and processed data are committed (small, and no API keys needed to rebuild). The holdout (`data/holdout/`) is never committed and is not opened before Part 2.
- Use the shared `train.csv`; do not make your own split.
- No API keys in the code or in notebooks.
- `git pull` before you start working, commit and push when you stop.
