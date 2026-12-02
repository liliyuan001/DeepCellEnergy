#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Purpose:
Select high-activity reference cells separately for each energy metabolic pathway.

Workflow:
1. Read the initial pathway score matrix and its aligned cell identifiers.
2. Apply the selected top_k, percentile, or threshold strategy to each pathway.
3. Save selected cell IDs, strategy settings, and a selection log.

Inputs:
- all_cells_energy_scores.pickle from 1_calculate_initial_pathway_scores.py.

Outputs:
- champion_cells_dict.pickle in OUTPUT_DATA_DIR, including the champions dictionary used by step 3.
- A timestamped champion_selection_log_*.txt in OUTPUT_LOG_DIR.

Usage:
- Set WORK_ROOT to the location used for initial scoring and choose STRATEGY_TYPE.
- The default top_k strategy selects up to 6000 cells per pathway.
- Configure TOP_PERCENT or THRESHOLD_DICT only when using the corresponding strategy.
"""

import pickle
import numpy as np
from datetime import datetime
from pathlib import Path


# ---------- User configuration ----------
WORK_ROOT = Path("Your_Path/DeepCellEnergy_work")
REFERENCE_ROOT = WORK_ROOT / "reference_construction"

INPUT_SCORE_PATH = REFERENCE_ROOT / "initial_pathway_scores/data/all_cells_energy_scores.pickle"
OUTPUT_BASE_DIR = REFERENCE_ROOT / "champion_cells"
OUTPUT_DATA_DIR = OUTPUT_BASE_DIR / "data"
OUTPUT_LOG_DIR = OUTPUT_BASE_DIR / "log"
LOG_FILE = OUTPUT_LOG_DIR / f"champion_selection_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

# Choose one strategy: "top_k", "percentile", or "threshold".
STRATEGY_TYPE = "top_k"

# Strategy A: select the highest-scoring K cells, or all cells if fewer exist.
TOP_K_NUM = 6000

# Strategy B: select Top P% by count; 1.0 means Top 1%.
# The count is rounded down, with a minimum of one cell.
TOP_PERCENT = 1.0

# Strategy C: example thresholds retained from the original script.
# Configure these values for the corresponding reference scores before use.
# These thresholds are inactive when STRATEGY_TYPE is "top_k" or "percentile".
THRESHOLD_DICT = {
    "Glycolysis": 100.0,
    "Gluconeogenesis": 50.0,
    "TCA cycle": 50.0,
    "OXPHOS": 300.0,
    "Aerobic glycolysis": 40.0,
    "PPP": 40.0,
    "Pyruvate metabolism": 60.0,
    "Lipid metabolism": 100.0,
    "Glutamate and glutamine metabolism": 20.0
}

EXPECTED_PATHWAYS = [
    "Glycolysis", "Gluconeogenesis", "TCA cycle", "OXPHOS", "Aerobic glycolysis",
    "PPP", "Pyruvate metabolism", "Lipid metabolism", "Glutamate and glutamine metabolism"
]


def validate_paths():
    """Check configured locations before creating output directories."""
    configured = {
        "INPUT_SCORE_PATH": INPUT_SCORE_PATH,
        "OUTPUT_BASE_DIR": OUTPUT_BASE_DIR,
        "OUTPUT_DATA_DIR": OUTPUT_DATA_DIR,
        "OUTPUT_LOG_DIR": OUTPUT_LOG_DIR
    }
    for name, path in configured.items():
        if "Your_Path" in str(path) or not path.is_absolute():
            raise ValueError(f"Set {name} to an absolute path before running: {path}")
    if not INPUT_SCORE_PATH.is_file():
        raise FileNotFoundError(f"Input score file not found: {INPUT_SCORE_PATH}")


def log(message):
    """Write a timestamped message to the console and log file."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    console_msg = f"[{timestamp}] {message}"
    print(console_msg, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as handle:
        handle.write(console_msg + "\n")


def load_data(path):
    """Load and validate the output of the initial pathway scoring script."""
    log(f"Loading scores from {path}...")
    with open(path, "rb") as handle:
        data = pickle.load(handle)

    required_keys = {"scores", "cell_ids", "pathway_names"}
    if not isinstance(data, dict) or not required_keys.issubset(data):
        raise ValueError("The input must contain scores, cell_ids, and pathway_names.")

    matrix = np.asarray(data["scores"])
    cell_ids = list(data["cell_ids"])
    pathway_names = list(data["pathway_names"])

    if matrix.ndim != 2 or matrix.dtype.kind not in "iuf":
        raise ValueError("scores must be a two-dimensional real numeric matrix.")
    if not cell_ids:
        raise ValueError("The reference cell pool is empty.")
    if matrix.shape != (len(cell_ids), len(pathway_names)):
        raise ValueError("Score matrix dimensions do not match cell_ids and pathway_names.")
    if not np.isfinite(matrix).all():
        raise ValueError("The score matrix contains NaN or infinite values.")
    if len(set(cell_ids)) != len(cell_ids):
        raise ValueError("cell_ids must be unique.")
    if len(set(pathway_names)) != len(pathway_names):
        raise ValueError("pathway_names must be unique.")
    if set(pathway_names) != set(EXPECTED_PATHWAYS):
        raise ValueError(f"Expected the nine pathway names: {EXPECTED_PATHWAYS}")

    return matrix, cell_ids, pathway_names


def select_by_top_k(scores, cell_ids, k):
    """Return up to K cell IDs and their scores in descending score order."""
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or k <= 0:
        raise ValueError("TOP_K_NUM must be a positive integer.")

    if k >= len(scores):
        top_indices = np.argsort(scores)[::-1]
    else:
        top_indices = np.argsort(scores)[-k:][::-1]

    selected_ids = [cell_ids[i] for i in top_indices]
    selected_scores = scores[top_indices]
    return selected_ids, selected_scores


def select_by_percentile(scores, cell_ids, percent):
    """Return Top P% by count, rounded down with a minimum of one cell."""
    if not isinstance(percent, (int, float, np.integer, np.floating)) or not np.isfinite(percent) or not 0 < percent <= 100:
        raise ValueError("TOP_PERCENT must be a finite number greater than 0 and at most 100.")

    n_cells = len(scores)
    k = int(n_cells * (percent / 100.0))
    k = max(1, k)
    return select_by_top_k(scores, cell_ids, k)


def select_by_threshold(scores, cell_ids, threshold):
    """Return cell IDs whose scores are strictly greater than the threshold."""
    if not isinstance(threshold, (int, float, np.integer, np.floating)) or not np.isfinite(threshold):
        raise ValueError("Each pathway threshold must be a finite number.")

    indices = np.where(scores > threshold)[0]
    if len(indices) == 0:
        return [], []

    sorted_relative_idx = np.argsort(scores[indices])[::-1]
    sorted_indices = indices[sorted_relative_idx]
    selected_ids = [cell_ids[i] for i in sorted_indices]
    selected_scores = scores[sorted_indices]
    return selected_ids, selected_scores


def main():
    validate_paths()
    if STRATEGY_TYPE not in ("top_k", "percentile", "threshold"):
        raise ValueError(f"Unknown selection strategy: {STRATEGY_TYPE}")

    OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log("=== Starting High-Activity Reference Cell Selection ===")
    log(f"Configured strategy: {STRATEGY_TYPE}")
    log(f"Output directory: {OUTPUT_DATA_DIR}")

    try:
        matrix, all_cell_ids, pathway_names = load_data(INPUT_SCORE_PATH)
    except Exception as error:
        log(f"Failed to load data: {error}")
        raise

    n_cells = len(all_cell_ids)
    log(f"Total reference pool size: {n_cells} cells")

    if STRATEGY_TYPE == "threshold":
        missing = [name for name in pathway_names if name not in THRESHOLD_DICT]
        if missing:
            raise ValueError(f"Missing pathway thresholds: {missing}")

    champion_dict = {}
    for i, p_name in enumerate(pathway_names):
        scores_col = matrix[:, i]

        if STRATEGY_TYPE == "top_k":
            selected_ids, selected_vals = select_by_top_k(scores_col, all_cell_ids, TOP_K_NUM)
            criteria_str = f"Top {TOP_K_NUM}"

        elif STRATEGY_TYPE == "percentile":
            selected_ids, selected_vals = select_by_percentile(scores_col, all_cell_ids, TOP_PERCENT)
            criteria_str = f"Top {TOP_PERCENT}%"

        else:
            thr = THRESHOLD_DICT[p_name]
            selected_ids, selected_vals = select_by_threshold(scores_col, all_cell_ids, thr)
            criteria_str = f"Score > {thr}"

        count = len(selected_ids)
        if count == 0:
            raise ValueError(f"No reference cells selected for {p_name}; review the selection criteria.")

        champion_dict[p_name] = selected_ids
        min_s = np.min(selected_vals)
        max_s = np.max(selected_vals)
        log(f"{p_name:<35} | Count: {count:<6} ({criteria_str}) | Range: {min_s:.1f} - {max_s:.1f}")

    save_path = OUTPUT_DATA_DIR / "champion_cells_dict.pickle"
    save_data = {
        "champions": champion_dict,
        "strategy": STRATEGY_TYPE,
        "config_snapshot": {
            "top_k": TOP_K_NUM,
            "percentile": TOP_PERCENT,
            "thresholds": THRESHOLD_DICT
        },
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    log(f"Saving results to {save_path}...")
    with save_path.open("wb") as handle:
        pickle.dump(save_data, handle)
    log("=== Selection Completed Successfully ===")


if __name__ == "__main__":
    main()