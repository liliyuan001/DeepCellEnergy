#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Purpose:
Build fixed pathway calibration parameters from pooled raw similarities.

Workflow:
1. Collect *_scores_subspace.csv files from the calibration reference pool.
2. Pool non-missing values and calculate each pathway's 1st and 99th percentiles using all values.
3. Save the calibration bounds and plot a sample of up to 100000 rows for inspection.

Inputs:
- Raw similarity CSVs from 4_calculate_subspace_cosine_similarity.py under CSV_ROOT.

Outputs:
- calibration_params.pickle with REF_MIN_DICT, REF_MAX_DICT, and STATS_SUMMARY.
- global_score_distribution.png under PLOT_DIR.

Usage:
- Set WORK_ROOT to the location used for raw similarity calculation.
- Use a fixed reference pool and the same pathway reference embeddings for all input CSVs.
- When scoring cells with a rebuilt reference set, select this calibration file together with its
  matching pathway reference embeddings.
"""

import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from datetime import datetime
from pathlib import Path

# ---------- User configuration ----------
WORK_ROOT = Path("Your_Path/DeepCellEnergy_work")
REFERENCE_ROOT = WORK_ROOT / "reference_construction"

CSV_ROOT = REFERENCE_ROOT / "raw_subspace_scores/csv_subspace"
PARAM_OUTPUT_PATH = REFERENCE_ROOT / "calibration/calibration_params.pickle"
PLOT_DIR = REFERENCE_ROOT / "calibration/plots_global_dist"


PATHWAY_NAMES = [
    "Glycolysis", "Gluconeogenesis", "TCA cycle",
    "OXPHOS", "Aerobic glycolysis", "PPP",
    "Pyruvate metabolism", "Lipid metabolism",
    "Glutamate and glutamine metabolism"
]


def write_log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(PARAM_OUTPUT_PATH), exist_ok=True)
    write_log("=== Calculating Exact Global Quantiles (No Sampling) ===")

    all_files = []
    for root, dirs, files in os.walk(CSV_ROOT):
        for f in files:
            if f.endswith("_scores_subspace.csv"):
                all_files.append(os.path.join(root, f))
    if not all_files:
        raise FileNotFoundError(f"No *_scores_subspace.csv files found in {CSV_ROOT}")

    write_log(f"Found {len(all_files)} CSV files. Reading all reference scores...")

    data_accumulator = []
    for f_path in tqdm(all_files, desc="Loading Data"):
        try:
            df = pd.read_csv(f_path, usecols=PATHWAY_NAMES)
            data_accumulator.append(df)
        except Exception as e:
            write_log(f"Error reading {f_path}: {e}")
            raise

    full_df = pd.concat(data_accumulator, ignore_index=True)
    write_log(f"Total cells loaded: {len(full_df):,}")

    ref_min_dict = {}
    ref_max_dict = {}
    stats_summary = []

    write_log("\nCalculating quantiles (1% and 99%)...")
    print(f"{'Pathway':<35} | {'Min (1%)':<10} | {'Max (99%)':<10} | {'Median':<10}")
    print("-" * 80)

    for col in PATHWAY_NAMES:
        series = full_df[col].dropna()

        p1 = np.percentile(series, 1)
        p99 = np.percentile(series, 99)
        median = np.median(series)

        ref_min_dict[col] = p1
        ref_max_dict[col] = p99
        print(f"{col:<35} | {p1:.4f}     | {p99:.4f}     | {median:.4f}")

        stats_summary.append({
            "Pathway": col,
            "P1": p1,
            "P99": p99,
            "Median": median,
            "Mean": np.mean(series),
            "Std": np.std(series)
        })


    save_data = {
        "REF_MIN_DICT": ref_min_dict,
        "REF_MAX_DICT": ref_max_dict,
        "STATS_SUMMARY": stats_summary
    }
    with open(PARAM_OUTPUT_PATH, "wb") as f:
        pickle.dump(save_data, f)
    write_log(f"\nCalibration parameters saved to: {PARAM_OUTPUT_PATH}")

    # Sampling affects only the plot, not the calibration parameters.
    write_log("Generating the distribution plot...")
    plot_df = full_df.sample(min(100000, len(full_df)))

    plt.figure(figsize=(18, 12))
    df_melt = plot_df.melt(var_name="Pathway", value_name="Raw Cosine Score")
    sns.violinplot(data=df_melt, x="Raw Cosine Score", y="Pathway", inner="quartile", orient="h")
    plt.title(f"Raw Subspace Score Distribution (Reference: {len(full_df):,}; Plotted: {len(plot_df):,} cells)", fontsize=16)
    plt.xlabel("Raw Cosine Similarity")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "global_score_distribution.png"), dpi=300)
    plt.close()

    write_log("Done.")


if __name__ == "__main__":
    main()