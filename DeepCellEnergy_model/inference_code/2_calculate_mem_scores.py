#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Purpose:
Calculate calibrated MEM pathway scores from existing cell embeddings.

Workflow:
1. Match cell embeddings to the paired H5AD metadata.
2. Calculate cosine similarities in the nine fixed 85-dimensional pathway subspaces.
3. Apply the reference P1/P99 calibration, clip to [0, 1], and save the nine pathway scores.

Inputs:
- dataset_emb.pkl from 1_inference_cell_embeddings.py and the paired H5AD.
- energy_pathway_emb.pickle and calibration_params.pickle from PRIOR_ROOT/MEM_reference.

Outputs:
- <DATASET_NAME>_metabolic_scores.csv in FINAL_CSV_ROOT.
- <DATASET_NAME>_with_scores.h5ad in FINAL_H5AD_ROOT and log.txt in OUTPUT_ROOT.

Usage:
- Set REPO_ROOT, WORK_ROOT, and DATASET_NAME; use an input H5AD without existing pathway-score
  columns.
- Defaults use the published reference resources; select both files together when using a rebuilt reference set.
"""

import os
import pickle
import pandas as pd
import numpy as np
import scanpy as sc
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime
from pathlib import Path

# ---------- User configuration ----------
REPO_ROOT = Path("Your_Path/DeepCellEnergy")
MODEL_ROOT = REPO_ROOT / "DeepCellEnergy_model"
PRIOR_ROOT = MODEL_ROOT / "prior_knowledge"
WORK_ROOT = Path("Your_Path/DeepCellEnergy_work")

ANCHOR_PATH = PRIOR_ROOT / "MEM_reference/energy_pathway_emb.pickle"
CALIBRATION_PARAM_PATH = PRIOR_ROOT / "MEM_reference/calibration_params.pickle"
CELL_EMB_PATH = WORK_ROOT / "cell_embeddings/dataset_emb.pkl"
H5AD_PATH = WORK_ROOT / "model_input/h5ad_data/normalized_qc_data.h5ad"
DATASET_NAME = "Your_Dataset"

OUTPUT_ROOT = WORK_ROOT / "MEM_scores"
FINAL_CSV_ROOT = OUTPUT_ROOT / "csv"
FINAL_H5AD_ROOT = OUTPUT_ROOT / "h5ad"
LOG_PATH = OUTPUT_ROOT / "log.txt"

# Preserve the pathway order used for the fixed subspace definitions.
PATHWAY_NAMES = [
    "Glycolysis", "Gluconeogenesis", "TCA cycle",
    "OXPHOS", "Aerobic glycolysis", "PPP",
    "Pyruvate metabolism", "Lipid metabolism",
    "Glutamate and glutamine metabolism"
]


def write_log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")


def get_subspace_slices():
    """Define the original nine fixed 85-dimensional slices."""
    slices = {}
    dim_per_pathway = 85
    for i, name in enumerate(PATHWAY_NAMES):
        start = i * dim_per_pathway
        end = (i + 1) * dim_per_pathway
        slices[name] = (start, end)
    return slices


def load_resources():
    """Load pathway reference embeddings and fixed calibration parameters."""
    write_log("Loading resources...")

    if not os.path.exists(ANCHOR_PATH):
        raise FileNotFoundError(f"Anchor file missing: {ANCHOR_PATH}")
    with open(ANCHOR_PATH, "rb") as f:
        anchor_data = pickle.load(f)
    anchor_dict = anchor_data["anchor_dict"]

    if not os.path.exists(CALIBRATION_PARAM_PATH):
        raise FileNotFoundError(f"Calibration file missing: {CALIBRATION_PARAM_PATH}")
    with open(CALIBRATION_PARAM_PATH, "rb") as f:
        calib_data = pickle.load(f)
    ref_min = calib_data["REF_MIN_DICT"]
    ref_max = calib_data["REF_MAX_DICT"]

    slices = get_subspace_slices()
    write_log("Resources loaded successfully.")
    return anchor_dict, ref_min, ref_max, slices


def process_one_dataset(anchor_dict, ref_min, ref_max, slices):

    if not os.path.exists(H5AD_PATH) or not os.path.exists(CELL_EMB_PATH):
        raise FileNotFoundError("The configured H5AD or cell embedding file does not exist.")

    adata = sc.read_h5ad(H5AD_PATH)
    with open(CELL_EMB_PATH, "rb") as f:
        emb_data = pickle.load(f)
    embs = emb_data["embeddings"]
    ids = emb_data["cell_ids"]

    df_emb = pd.DataFrame(embs, index=ids)
    common_cells = adata.obs_names.intersection(df_emb.index)
    if len(common_cells) == 0:
        raise ValueError("No shared cell IDs between the H5AD file and cell embeddings.")

    adata_subset = adata[common_cells].copy()
    cell_vectors = df_emb.loc[adata_subset.obs_names].values
    write_log(f"Matched cells: {len(common_cells)}")

    final_scores_dict = {}
    for name in PATHWAY_NAMES:
        # Select the same pathway subspace from cell and reference embeddings.
        start, end = slices[name]
        cell_sub = cell_vectors[:, start:end]
        anchor_sub = anchor_dict[name][start:end].reshape(1, -1)

        # cosine_similarity performs L2 normalization internally.
        raw_sim = cosine_similarity(cell_sub, anchor_sub).flatten()

        # Apply the fixed reference P1/P99 calibration.
        p_min = ref_min[name]
        p_max = ref_max[name]
        r = p_max - p_min
        if r <= 1e-9: r = 1.0  

        calibrated = (raw_sim - p_min) / r
        final_scores_dict[name] = np.clip(calibrated, 0.0, 1.0)

    # Retain the original metadata and append the nine MEM score columns.
    score_df = pd.DataFrame(final_scores_dict, index=adata_subset.obs_names)
    adata_subset.obs = pd.concat([adata_subset.obs, score_df], axis=1)

    csv_path = os.path.join(FINAL_CSV_ROOT, f"{DATASET_NAME}_metabolic_scores.csv")
    adata_subset.obs.to_csv(csv_path)

    h5ad_out_path = os.path.join(FINAL_H5AD_ROOT, f"{DATASET_NAME}_with_scores.h5ad")
    adata_subset.write_h5ad(h5ad_out_path)

    write_log(f"CSV saved to: {csv_path}")
    write_log(f"H5AD saved to: {h5ad_out_path}")


def main():
    os.makedirs(FINAL_CSV_ROOT, exist_ok=True)
    os.makedirs(FINAL_H5AD_ROOT, exist_ok=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    write_log("=== DeepCellEnergy: MEM Score Calculation from Cell Embeddings ===")
    anchor_dict, ref_min, ref_max, slices = load_resources()
    process_one_dataset(anchor_dict, ref_min, ref_max, slices)
    write_log("=== MEM Score Calculation Completed ===")


if __name__ == "__main__":
    main()