# MS&E 226 — Predicting EV charger siting in California

One row = one California census tract (2020 boundaries, 11-digit GEOID).
Outcome `has_dcfc` = 1 if the tract contains at least one open, public DC fast charging station (AFDC).

## Repository layout

```text
data/              raw downloads, the processed dataset, folds and imputation constants (holdout not tracked)
data_processing/   build_dataset.py, split_dataset.py -- run once, in that order
helpers/           evaluate.py, folds.py, impute.py -- shared code every notebook imports
                   export_figures.py -- copies the key figures into figures/
exploration/       data_exploration, subgroup_analysis, missing_values -- questions (b) to (e)
models/            one notebook per model family
results/           per-fold CV scores, searches and chosen settings written by the model notebooks
figures/           the key figures, exported from the notebooks
```

Scripts and notebooks find the repo root themselves, so they run from any folder. A new notebook needs
the same three lines at the top of its setup cell as the existing ones, before importing from `helpers/`:

```python
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "helpers").is_dir())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "helpers"))
```

## Setup

Requires Python 3.9 or later (geopandas 1.x).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost also needs the OpenMP runtime: `brew install libomp`.

## Build the dataset

1. Download the manual files below into `data/raw/` (keep the zips zipped).
2. Set both API keys in the terminal (free; never put them in the code):
   `export NREL_API_KEY=...` ([signup](https://developer.nlr.gov/signup/)) and
   `export CENSUS_API_KEY=...` ([signup](https://api.census.gov/data/key_signup.html)).
   They are only needed on the first run: the downloads are then cached in `data/raw/`.
3. Run `python data_processing/build_dataset.py`. Output: `data/processed/ca_tracts_dataset.csv` and `data/processed/build_log.json`.

ACS, AFDC and OpenStreetMap substations are downloaded by the script on the first run and cached in `data/raw/`.
These cached files and the processed dataset are committed, so a fresh clone can rebuild without API keys.

## Train / test split

Run `python data_processing/split_dataset.py` once, after the build: a random 80/20 split of the tracts (seed 226).
Output: `data/processed/train.csv`, `data/holdout/test.csv` (not tracked by git) and `data/processed/split_log.json`.
The same seed and dataset always give the same split, so a teammate can regenerate the identical test set.
The script refuses to overwrite an existing test set.

## Data exploration

All three notebooks are in `exploration/` and read `data/processed/train.csv` only.

`data_exploration.ipynb` — questions (b) and (c): associations with the outcome and correlations among covariates.

`subgroup_analysis.ipynb` — question (d): natural subgroups and how they differ.

`missing_values.ipynb` — question (e): what is missing, why, and the imputation we chose.

## Missing values

`helpers/impute.py` holds the imputation. The fill values are the training-set medians of the seven incomplete
columns, fit once in `missing_values.ipynb` and frozen in `data/processed/impute_params.json`.
`median_hh_income` is filled from the tract's own county (state median as a fallback for counties with
fewer than 10 real values); the other six use the state median. Part 2 applies them to the holdout
without recomputing anything:

```python
from impute import apply_imputer, load_params
test_ready = apply_imputer(test, load_params())
```

Inside cross-validation, refit per fold instead — the frozen constants have seen every fold, so using
them there would leak:

```python
from impute import impute_fold
tr, va = impute_fold(X.iloc[train_idx], X.iloc[valid_idx])
```

It also adds two indicator columns, `no_household` and `income_suppressed`. Nothing in `impute.py`
writes to disk or modifies the frame you pass it: the filled values are always a copy, and
`train.csv` and `ca_tracts_dataset.csv` stay as `build_dataset.py` wrote them.

## Cross-validation folds

`helpers/folds.py` assigns each development tract to one of 5 folds, stratified on `has_dcfc`, seed 226.
Run it once after `split_dataset.py` (`python helpers/folds.py`); it refuses to overwrite an existing `data/processed/folds.csv`,
because re-carving the folds would make every result computed so far incomparable.

Every model, every feature set and the baseline read that same file, so all comparisons use identical
splits by construction:

```python
from folds import cv_splits
for train_idx, valid_idx in cv_splits(train):
    ...
```

Folds are matched on `GEOID`, not row order. The holdout has no folds.

## Evaluating a model

`helpers/evaluate.py` scores every model the same way: the shared folds, `impute_fold` inside each fold, and
the same metrics. A model is a function `(train_fold, valid_fold) -> P(has_dcfc = 1)` for the
validation rows; `sklearn_model` wraps any scikit-learn classifier and one-hot encodes `urban_class`
and `region` from the training fold.

Every model is scored on the two feature sets defined in `evaluate.py` (`FEATURE_SETS`): **Set A**,
19 covariates (everything except `acs_pop` and `housing_units`, which are exactly density × area), and
**Set B**, 12 covariates, one per group of near-duplicates. `cross_validate_sets` scores an estimator
on both and labels the rows `[A]` and `[B]`. Use it rather than `sklearn_model` alone, which defaults
to every column.

```python
from evaluate import cross_validate, cross_validate_sets, summarize, base_rate
results = pd.concat([cross_validate(base_rate, train, "base rate"),
                     cross_validate_sets(my_estimator, train, "my model")])
summarize(results)
```

The primary metric is **log-loss**; ROC AUC, PR AUC, Brier and accuracy are reported alongside it.
Accuracy alone is misleading here: always predicting "no charger" scores 0.82. The base rate scores
log-loss 0.4715 on these folds — the bar to clear.

| Notebook | Model | Set A | Set B |
|---|---|---|---|
| `model_logistic.ipynb` | Ridge logistic + density × `urban_class` | 0.4351 | 0.4375 |
| `model_tree.ipynb` | Single CART tree: grid over depth × leaf size, then cost-complexity pruning | 0.4420 | 0.4410 |
| `model_random_forest.ipynb` | Random forest, 500 trees: grid over covariates per split × leaf size | 0.4184 | 0.4222 |
| `model_xgboost.ipynb` | XGBoost, random search over 30 configurations per set | 0.4158 | 0.4193 |

Mean CV log-loss over the 5 folds. The notebooks are in `models/`; per-fold scores and chosen settings
are in `results/`.

## Figures

`figures/` holds the key figures, numbered in report order. All but two are copied from the saved
notebook outputs by `python helpers/export_figures.py`; rerun it after re-executing a notebook. The list
of figures and the cell each one comes from is at the top of that script. The exceptions are the two
tables: figure 09, the model comparison, which `python helpers/model_table.py` rebuilds from the
per-fold scores in `results/`, and figure 13, the holdout evaluation, which `python helpers/test_table.py`
rebuilds from `results/test_scores.csv` and the same per-fold scores.

Figure 14 and the Part 2 report tables in `reports/` (Tables 3 and 4) are drawn from `results/` by
`python helpers/bootstrap_report.py` and `python helpers/multiple_testing_table.py`; rerun them after
re-executing the bootstrap or multiple-testing notebook.

| File | What it shows | From |
|---|---|---|
| `01_tract_map.png` | Training tracts with and without a DC fast charger | `data_exploration.ipynb` |
| `02_covariate_association.png` | Pearson and Spearman association of each covariate with the outcome | `data_exploration.ipynb` |
| `03_charger_rate_by_decile.png` | Share of tracts with a charger by decile of each covariate | `data_exploration.ipynb` |
| `04_charger_rate_by_category.png` | Share of tracts with a charger by `urban_class`, `sb535_dac`, `ruca_primary` and `region` | `data_exploration.ipynb` |
| `05_density_vs_area.png` | Density vs tract area, and the charger rate by area within each urban class | `data_exploration.ipynb` |
| `06_covariate_correlations.png` | Spearman correlation matrix, clustered | `data_exploration.ipynb` |
| `07_missing_values_map.png` | Which tracts miss which variables, grouped by mechanism | `missing_values.ipynb` |
| `08_model_comparison.png` | CV log-loss of every model on the same 5 folds | `model_random_forest.ipynb` |
| `09_model_comparison_table.png` | Table: log-loss, ROC AUC and PR AUC as mean (std) over the 5 folds, best in bold | `helpers/model_table.py` |
| `10_calibration_xgboost.png` | Calibration and predicted-probability spread, tuned XGBoost | `model_xgboost.ipynb` |
| `11_permutation_importance_rf.png` | Permutation importance, tuned random forest | `model_random_forest.ipynb` |
| `12_decision_tree_set_b.png` | The pruned decision tree on Set B, first four levels | `model_tree.ipynb` |
| `13_test_evaluation_table.png` | Table: XGBoost (Set A) and the base rate, Part 1 cross-validation vs the holdout | `helpers/test_table.py` |
| `14_bootstrap_ci.png` | Standard, normal-bootstrap and percentile-bootstrap 95% intervals per coefficient, Part 2 (c) | `helpers/bootstrap_report.py` |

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
