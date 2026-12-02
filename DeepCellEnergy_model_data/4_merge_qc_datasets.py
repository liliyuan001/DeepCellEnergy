#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Purpose:
Merge sample-level QC count matrices into one AnnData object.

Workflow:
1. Collect each sample's QC H5AD file and attach organ, cancer, and sample metadata.
2. Concatenate matrices with an outer gene join and make cell identifiers unique.

Inputs:
- QC H5AD files from 2_quality_control.py: root_dir/organ/cancer/sample/cancer_sample_model_QC.h5ad.

Outputs:
- all_merged_data.h5ad under WORK_ROOT/merged_data.
- all_merge_log.txt under WORK_ROOT/merged_data/logs.

Usage:
- Set WORK_ROOT to the same location used for QC.
- Use output_file as h5ad_path in 5_normalize_and_build_model_inputs.py.
"""

import os
import sys
import logging
import scanpy as sc
import anndata as ad
from tqdm import tqdm
from pathlib import Path

# ---------- User configuration ----------
WORK_ROOT = Path("Your_Path/DeepCellEnergy_work")

root_dir = WORK_ROOT / "pretraining_QC/data"
output_file = WORK_ROOT / "merged_data/all_merged_data.h5ad"
log_path = WORK_ROOT / "merged_data/logs/all_merge_log.txt"

def main():
    # ========== Logging ==========
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode='w', encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    log = logging.getLogger()
    adatas = []

    # Traverse organ/cancer_type/sample_id directories.
    for organ in tqdm(os.listdir(root_dir), desc="Organ"):
        organ_path = os.path.join(root_dir, organ)
        if not os.path.isdir(organ_path):
            continue

        for cancer_type in os.listdir(organ_path):
            cancer_path = os.path.join(organ_path, cancer_type)
            if not os.path.isdir(cancer_path):
                continue

            for sample_id in os.listdir(cancer_path):
                sample_path = os.path.join(cancer_path, sample_id)
                if not os.path.isdir(sample_path):
                    continue

                h5ad_path = os.path.join(sample_path, f"{cancer_type}_{sample_id}_model_QC.h5ad")
                if not os.path.isfile(h5ad_path):
                    continue

                try:
                    adata = sc.read_h5ad(h5ad_path)
                    adata.obs['organ'] = organ
                    adata.obs['cancer_type'] = cancer_type
                    adata.obs['sample_id'] = sample_id
                    adatas.append(adata)
                except Exception as e:
                    log.error(f"Failed to read: {h5ad_path}, error: {e}")
                    raise

    if not adatas:
        log.error("No matching QC H5AD files were found.")
        raise RuntimeError("No matching QC H5AD files were found.")

    log.info(f"Loaded {len(adatas)} samples. Merging...")
    try:
        adata_merged = ad.concat(adatas, join='outer', label='sample_id', keys=[a.obs['sample_id'].iloc[0] for a in adatas])
        adata_merged.obs_names_make_unique()
        log.info(f"Merged data: {adata_merged.shape[0]} cells, {adata_merged.shape[1]} genes")
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        adata_merged.write(output_file)
        log.info(f"Merged H5AD saved to: {output_file}")
    except Exception as e:
        log.error(f"Failed to merge or save data, error: {e}")
        raise


if __name__ == "__main__":
    main()