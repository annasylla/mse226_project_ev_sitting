"""
MS&E 226 project -- copy the key figures out of the notebooks into figures/.

Run after re-executing a notebook:  python helpers/export_figures.py

Each figure is read from the saved output of one notebook cell, so nothing is recomputed and
the PNG is exactly what the notebook shows. Cells are found by their id, which survives edits
and reordering; if a cell is deleted or stops drawing, the script says which one and moves on.
"""
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]     # repo root, whatever folder this is run from
OUT = ROOT / "figures"

# file name -> (notebook, cell id, which image in that cell's output). Numbered in report order.
FIGURES = {
    "01_tract_map.png":                ("exploration/data_exploration.ipynb", "bd737a19", 0),
    "02_covariate_association.png":    ("exploration/data_exploration.ipynb", "75358a1b", 0),
    "03_charger_rate_by_decile.png":   ("exploration/data_exploration.ipynb", "1916b692", 0),
    "04_charger_rate_by_category.png": ("exploration/data_exploration.ipynb", "b7766361", 0),
    "05_density_vs_area.png":          ("exploration/data_exploration.ipynb", "9ecbd772", 0),
    "06_covariate_correlations.png":   ("exploration/data_exploration.ipynb", "02a1ff7b", 1),
    "07_missing_values_map.png":       ("exploration/missing_values.ipynb", "f315f1c1", 0),
    "08_model_comparison.png":         ("models/model_random_forest.ipynb", "178db369", 0),
    # 09_model_comparison_table.png is not a notebook output: helpers/model_table.py draws it.
    "10_calibration_xgboost.png":      ("models/model_xgboost.ipynb", "xgb13cell", 0),
    "11_permutation_importance_rf.png": ("models/model_random_forest.ipynb", "c59abacf", 0),
    "12_decision_tree_set_b.png":      ("models/model_tree.ipynb", "b1d6897f", 1),
    # 13_test_evaluation_table.png is not a notebook output: helpers/test_table.py draws it.
}


def cell_images(notebook, cell_id):
    """The PNG outputs of one cell, in display order."""
    cells = json.loads((ROOT / notebook).read_text())["cells"]
    cell = next((c for c in cells if c.get("id") == cell_id), None)
    if cell is None:
        raise KeyError(f"no cell with id {cell_id} in {notebook}")
    return [o["data"]["image/png"] for o in cell.get("outputs", []) if "image/png" in o.get("data", {})]


def main():
    OUT.mkdir(exist_ok=True)
    failed = []
    for name, (notebook, cell_id, k) in FIGURES.items():
        try:
            png = cell_images(notebook, cell_id)[k]
        except (KeyError, IndexError) as e:
            failed.append(name)
            print(f"skipped {name}: {e if isinstance(e, KeyError) else f'cell {cell_id} has no image #{k}'}")
            continue
        (OUT / name).write_bytes(base64.b64decode(png))
        print(f"wrote figures/{name}  <- {notebook}")
    if failed:
        sys.exit(f"{len(failed)} figure(s) not exported -- update FIGURES in {Path(__file__).name}")


if __name__ == "__main__":
    main()
