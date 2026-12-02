#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Purpose:
Map gene symbols to Ensembl IDs for DeepCellEnergy preprocessing.

Workflow:
1. Read H5AD files recursively and match gene symbols to the supplied dictionary.
2. Keep mapped genes, make duplicate IDs unique, and save the mapped matrices.

Inputs:
- H5AD files with gene symbols in var_names; expression values are preserved.
- symbol_to_ensemble_dict.pickle from the published Dictionary resources.

Outputs:
- Mapped H5AD files under output_root, preserving input names and relative paths.
- mapping_log.txt under log_dir.

Usage:
- Set REPO_ROOT and WORK_ROOT to absolute paths and prepare input_root.
- For the next QC step, use organ/cancer/*_count.h5ad as the input layout.
"""

import scanpy as sc
import pickle
from pathlib import Path
from tqdm import tqdm
import logging


# ---------- User configuration ----------
REPO_ROOT = Path("Your_Path/DeepCellEnergy")
MODEL_ROOT = REPO_ROOT / "DeepCellEnergy_model"
PRIOR_ROOT = MODEL_ROOT / "prior_knowledge"
WORK_ROOT = Path("Your_Path/DeepCellEnergy_work")

input_root = WORK_ROOT / "input_h5ad"
output_root = WORK_ROOT / "output_h5ad_ensembl/data"
log_dir = WORK_ROOT / "output_h5ad_ensembl/logs"
symbol_to_ensembl_path = PRIOR_ROOT / "Dictionary/dict_pickle/symbol_to_ensemble_dict.pickle"


def main():

    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "mapping_log.txt"
    logging.basicConfig(
        filename=log_file,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        encoding="utf-8"
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(message)s"))
    logging.getLogger().addHandler(console)

    # Load the gene symbol-to-Ensembl ID mapping.
    with open(symbol_to_ensembl_path, "rb") as f:
        HOGO_gene = pickle.load(f)

    all_h5ad_files = list(input_root.rglob("*.h5ad"))
    logging.info(f"Found {len(all_h5ad_files)} H5AD files. Starting gene mapping...\n")

    for h5ad_file in tqdm(all_h5ad_files):
        try:
            rel_path = h5ad_file.relative_to(input_root)
            out_path = output_root / rel_path
            out_path.parent.mkdir(parents=True, exist_ok=True)

            adata = sc.read_h5ad(h5ad_file)

            mapped = adata.var.index.to_series().map(HOGO_gene)
            valid_mask = mapped.notna()
            before, after = adata.n_vars, valid_mask.sum()

            if after == 0:
                logging.warning(f"[Skipped] {rel_path}: no mapped genes ({before} input genes).")
                continue

            adata = adata[:, valid_mask].copy()
            adata.var.index = mapped[valid_mask]

            adata.var_names_make_unique()

            adata.write(out_path)
            logging.info(f"[Saved] {rel_path}: {before} input genes -> {after} mapped genes")

        except Exception as e:
            logging.error(f"[Error] {h5ad_file}: {e}")

    logging.info("Finished processing input files.")


if __name__ == "__main__":
    main()