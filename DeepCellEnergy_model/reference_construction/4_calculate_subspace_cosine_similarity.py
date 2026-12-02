#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Purpose:
Calculate raw pathway subspace similarities for a calibration reference dataset.

Workflow:
1. Load the newly built pathway reference embeddings and complete-cell embeddings.
2. Align cell IDs to the paired H5AD and calculate nine 85-dimensional subspace cosine similarities.
3. Save the raw similarities for calibration parameter construction.

Inputs:
- energy_pathway_emb.pickle from 3_build_pathway_reference_embeddings.py.
- Cell embeddings from 1_inference_cell_embeddings.py and their paired H5AD.

Outputs:
- <DATASET_NAME>_metabolic_scores_subspace.csv in RESULT_OUTPUT_ROOT.
- <DATASET_NAME>_with_score_subspace.h5ad in H5AD_OUTPUT_ROOT and log_subspace.txt in OUTPUT_ROOT.

Usage:
- Set WORK_ROOT and DATASET_NAME; use cells from the fixed calibration reference pool.
- Use the same pretrained model and resources for complete-cell and pathway reference embeddings.
- Use an H5AD without existing pathway-score columns; outputs contain raw, uncalibrated
  similarities.
"""

import os
import pickle
import pandas as pd
import scanpy as sc
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime
from pathlib import Path

# ---------- User configuration ----------
WORK_ROOT = Path("Your_Path/DeepCellEnergy_work")
REFERENCE_ROOT = WORK_ROOT / "reference_construction"

ANCHOR_PATH = REFERENCE_ROOT / "pathway_reference_embeddings/data/energy_pathway_emb.pickle"
CELL_EMB_PATH = WORK_ROOT / "cell_embeddings/dataset_emb.pkl"
H5AD_PATH = WORK_ROOT / "model_input/h5ad_data/normalized_qc_data.h5ad"
DATASET_NAME = "Your_Dataset"

OUTPUT_ROOT = REFERENCE_ROOT / "raw_subspace_scores"
RESULT_OUTPUT_ROOT = OUTPUT_ROOT / "csv_subspace"
H5AD_OUTPUT_ROOT = OUTPUT_ROOT / "h5ad_subspace"
LOG_PATH = OUTPUT_ROOT / "log_subspace.txt"


def write_log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(f"[{timestamp}] {message}\n")


def get_subspace_slices():
    """Define the original nine fixed 85-dimensional slices."""
    ORDERED_NAMES = [
        "Glycolysis", "Gluconeogenesis", "TCA cycle",
        "OXPHOS", "Aerobic glycolysis", "PPP",
        "Pyruvate metabolism", "Lipid metabolism",
        "Glutamate and glutamine metabolism"
    ]

    slices = {}
    dim_per_pathway = 85
    for i, name in enumerate(ORDERED_NAMES):
        start = i * dim_per_pathway
        end = (i + 1) * dim_per_pathway
        slices[name] = (start, end)
    return slices, ORDERED_NAMES


def load_resources():
    write_log(f"Loading pathway reference embeddings: {ANCHOR_PATH}")
    if not os.path.exists(ANCHOR_PATH):
        raise FileNotFoundError(f"Reference embedding file not found: {ANCHOR_PATH}")

    with open(ANCHOR_PATH, "rb") as handle:
        data = pickle.load(handle)
    anchor_dict = data["anchor_dict"]

    slices, ordered_names = get_subspace_slices()
    for name in ordered_names:
        if name not in anchor_dict:
            raise ValueError(f"Missing pathway reference embedding: {name}")

    write_log("Reference embeddings loaded; subspace definitions are ready.")
    return anchor_dict, slices, ordered_names


def process_one_task(anchor_dict, slices, ordered_names):

    if not os.path.exists(H5AD_PATH) or not os.path.exists(CELL_EMB_PATH):
        raise FileNotFoundError("The configured H5AD or cell embedding file does not exist.")

    adata = sc.read_h5ad(H5AD_PATH)
    with open(CELL_EMB_PATH, "rb") as handle:
        emb_data = pickle.load(handle)
    embs = emb_data["embeddings"]
    ids = emb_data["cell_ids"]

    df_emb = pd.DataFrame(embs, index=ids)
    common_cells = adata.obs_names.intersection(df_emb.index)
    if len(common_cells) == 0:
        raise ValueError("No shared cell IDs between the H5AD file and cell embeddings.")

    adata_subset = adata[common_cells].copy()
    cell_vectors = df_emb.loc[adata_subset.obs_names].values
    write_log(f"Matched cells: {len(common_cells)}")

    # Calculate cosine similarity within each pathway's fixed subspace.
    scores_dict = {}
    for name in ordered_names:
        start, end = slices[name]

        cell_sub = cell_vectors[:, start:end]
        anchor_vec = anchor_dict[name]
        anchor_sub = anchor_vec[start:end].reshape(1, -1)

        sim = cosine_similarity(cell_sub, anchor_sub).flatten()
        scores_dict[name] = sim

    score_df = pd.DataFrame(scores_dict, index=adata_subset.obs_names)
    adata_subset.obs = pd.concat([adata_subset.obs, score_df], axis=1)

    csv_path = os.path.join(RESULT_OUTPUT_ROOT, f"{DATASET_NAME}_metabolic_scores_subspace.csv")
    adata_subset.obs.to_csv(csv_path)

    h5ad_out_path = os.path.join(H5AD_OUTPUT_ROOT, f"{DATASET_NAME}_with_score_subspace.h5ad")
    adata_subset.write_h5ad(h5ad_out_path)

    write_log(f"CSV saved to: {csv_path}")
    write_log(f"H5AD saved to: {h5ad_out_path}")


def main():
    os.makedirs(RESULT_OUTPUT_ROOT, exist_ok=True)
    os.makedirs(H5AD_OUTPUT_ROOT, exist_ok=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    write_log("=== Starting Raw Subspace Cosine Similarity Calculation ===")
    anchor_dict, slices, ordered_names = load_resources()
    process_one_task(anchor_dict, slices, ordered_names)
    write_log("=== Calculation Completed ===")


if __name__ == "__main__":
    main()