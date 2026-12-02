#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Purpose:
Filter single-cell count matrices and build sample-level TDigest summaries.

Workflow:
1. Require >=4 input cells, >=200 detected genes per cell, >=7 protein-coding/miRNA genes per cell,
   and >=3 expressing cells per gene.
2. Retain cells with positive counts, mitochondrial fraction <0.15, and count/fraction z-scores
   strictly between -3 and 3.
3. Keep core genes, run Scrublet per sample, and retain predicted singlets.
4. Save count matrices, summarize nonzero count-normalized expression, and report QC results.

Inputs:
- Unnormalized H5AD counts with Ensembl IDs: INPUT_ROOT/organ/cancer/*_count.h5ad.
- Matching protein, miRNA, mito, and core dictionaries from GENE_DICT_ROOT.

Outputs:
- Per-sample *_model_QC.h5ad, *_model_QC.loom, and *_median_digest_dict.pickle files.
- qc_log.txt and qc_summary.xlsx under WORK_ROOT/pretraining_QC/logs.

Usage:
- Set REPO_ROOT and WORK_ROOT; INPUT_ROOT receives the output of 1_map_gene_symbols_to_ensembl.py.
- Scrublet uses min(n_cells / 1000 * 0.008, 0.10) as the expected doublet rate.
- TDigest values are counts / total_counts * 10000; total_counts is recorded before core-gene
  filtering.
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import zscore
import scipy.sparse as sp
import pickle
from tqdm import tqdm
import scanpy as sc
import loompy as lp
import crick
from pathlib import Path

# ---------- User configuration ----------
REPO_ROOT = Path("Your_Path/DeepCellEnergy")
MODEL_ROOT = REPO_ROOT / "DeepCellEnergy_model"
PRIOR_ROOT = MODEL_ROOT / "prior_knowledge"
WORK_ROOT = Path("Your_Path/DeepCellEnergy_work")

INPUT_ROOT = WORK_ROOT / "output_h5ad_ensembl/data"
OUTPUT_ROOT = WORK_ROOT / "pretraining_QC/data"
LOG_FILE = WORK_ROOT / "pretraining_QC/logs/qc_log.txt"
EXCEL_FILE = WORK_ROOT / "pretraining_QC/logs/qc_summary.xlsx"
GENE_DICT_ROOT = PRIOR_ROOT / "Dictionary/dict_pickle/ensemble"


PICKLE_PATHS = {
    "protein": os.path.join(GENE_DICT_ROOT, "protein.pickle"),
    "miRNA": os.path.join(GENE_DICT_ROOT, "miRNA.pickle"),
    "mito": os.path.join(GENE_DICT_ROOT, "mito.pickle"),
    "core": os.path.join(GENE_DICT_ROOT, "core.pickle")
}


def filter_by_total_cells(adata, min_cells=4):
    """Require the original minimum number of input cells."""
    return None if len(adata) < min_cells else adata


def gene_mRNA_miRNA_number_filter(adata, gene_list, min_genes=7):
    """Retain cells expressing at least min_genes genes from gene_list."""
    gene_mask = adata.var_names.isin(gene_list)
    f_adata = adata[:, gene_mask]
    if sp.issparse(f_adata.X):
        gene_counts = (f_adata.X > 0).sum(axis=1).A1
    else:
        gene_counts = np.count_nonzero(f_adata.X, axis=1)

    cell_mask = gene_counts >= min_genes
    return adata[cell_mask]


def standard_deviation_filter(adata, gene_list):
    """Retain the original mitochondrial fraction and z-score filtering logic."""
    if sp.issparse(adata.X):
        total_counts = adata.X.sum(axis=1).A1
    else:
        total_counts = np.array(adata.X.sum(axis=1)).squeeze()

    idx = total_counts > 0
    adata = adata[idx, :]
    total_counts = total_counts[idx]
    adata = adata.copy()

    gene_name = adata.var.index.tolist()
    index = [gene in gene_list for gene in gene_name]
    mito_adata = adata[:, index]
    if sp.issparse(mito_adata.X):
        mito_counts = mito_adata.X.sum(axis=1).A1
    else:
        mito_counts = np.array(mito_adata.X.sum(axis=1)).squeeze()
    mito_percentage = mito_counts / total_counts

    mito_percentage_threshold = 0.15
    keep_cells = mito_percentage < mito_percentage_threshold
    adata = adata[keep_cells, :]

    if sp.issparse(adata.X):
        total_counts = adata.X.sum(axis=1).A1
    else:
        total_counts = np.array(adata.X.sum(axis=1)).squeeze()

    adata = adata.copy()
    adata.obs["total_counts"] = total_counts

    gene_name = adata.var.index.tolist()
    index = [gene in gene_list for gene in gene_name]
    mito_adata = adata[:, index]
    if sp.issparse(mito_adata.X):
        mito_counts = mito_adata.X.sum(axis=1).A1
    else:
        mito_counts = np.array(mito_adata.X.sum(axis=1)).squeeze()
    mito_percentage = mito_counts / total_counts

    total_counts_zscore = zscore(total_counts)
    mito_percentage_zscore = zscore(mito_percentage)
    keep_cells = (
        (total_counts_zscore > -3) &
        (total_counts_zscore < 3) &
        (mito_percentage_zscore > -3) &
        (mito_percentage_zscore < 3)
    )
    return adata[keep_cells, :]


def doublet_filter(adata):
    """Remove Scrublet-predicted doublets using a cell-count-dependent expected rate."""
    if adata.is_view:
        adata = adata.copy()

    n_cells = adata.n_obs
    expected_doublet_rate = (n_cells / 1000) * 0.008
    expected_doublet_rate = min(expected_doublet_rate, 0.10)

    n_cells_before_doublet = adata.n_obs
    sc.pp.scrublet(adata, expected_doublet_rate=expected_doublet_rate)
    adata = adata[~adata.obs["predicted_doublet"], :].copy()

    n_cells_after_doublet = adata.n_obs
    doublets_removed = n_cells_before_doublet - n_cells_after_doublet
    adata.uns["doublet_filter_summary"] = {
        "cells_before": int(n_cells_before_doublet),
        "cells_after": int(n_cells_after_doublet),
        "doublets_removed": int(doublets_removed),
        "expected_doublet_rate": float(expected_doublet_rate)
    }
    return adata


def core_gene_filter(adata, gene_list):
    """Retain the genes specified by core_list."""
    mask = adata.var.index.isin(gene_list)
    return adata[:, mask]


def QC(adata_path, protein_list, miRNA_list, mito_list, core_list, output_path_h5ad=None, output_path_loom=None):
    """Return the QC-filtered AnnData and an error message, if any."""
    try:
        adata = sc.read_h5ad(adata_path)
        if adata.is_view:
            adata = adata.copy()
    except Exception as e:
        return None, f"Failed to read input: {e}"

    adata.var_names_make_unique()
    adata.obs_names_make_unique()

    adata = filter_by_total_cells(adata, min_cells=4)
    if adata is None:
        return None, "Fewer than four input cells"

    try:
        sc.pp.filter_cells(adata, min_genes=200)
        if adata.shape[0] == 0 or adata.shape[1] == 0:
            return None, "Empty data after the minimum detected-gene filter"
    except Exception as e:
        return None, f"Detected-gene filtering failed: {e}"

    try:
        adata = gene_mRNA_miRNA_number_filter(adata, gene_list=protein_list + miRNA_list)
        if adata.shape[0] == 0 or adata.shape[1] == 0:
            return None, "Empty data after protein-coding/miRNA gene filtering"
    except Exception as e:
        return None, f"Protein-coding/miRNA gene filtering failed: {e}"

    try:
        sc.pp.filter_genes(adata, min_cells=3)
        if adata.shape[0] == 0 or adata.shape[1] == 0:
            return None, "Empty data after the minimum gene-detection cell filter"
    except Exception as e:
        return None, f"Gene-detection cell filtering failed: {e}"

    try:
        adata = standard_deviation_filter(adata, mito_list)
        if adata.shape[0] == 0 or adata.shape[1] == 0:
            return None, "Empty data after mitochondrial fraction and z-score filtering"
    except Exception as e:
        return None, f"Mitochondrial fraction and z-score filtering failed: {e}"

    try:
        adata = core_gene_filter(adata, core_list)
        if adata.shape[0] == 0 or adata.shape[1] == 0:
            return None, "Empty data after core-gene filtering"
    except Exception as e:
        return None, f"Core-gene filtering failed: {e}"

    try:
        adata = doublet_filter(adata)
        if adata.shape[0] == 0 or adata.shape[1] == 0:
            return None, "Empty data after doublet removal"
    except Exception as e:
        return None, f"Doublet filtering failed: {e}"

    try:
        os.makedirs(os.path.dirname(output_path_h5ad), exist_ok=True)
        os.makedirs(os.path.dirname(output_path_loom), exist_ok=True)
        adata.write(output_path_h5ad)
        adata.write_loom(output_path_loom)
    except Exception as e:
        return None, f"Failed to save QC outputs: {e}"

    return adata, None


def compute_median_digest(input_path, output_path):
    """Summarize nonzero normalized expression from the singlet Loom output."""
    try:
        with lp.connect(input_path) as data:
            for candidate in ["Gene", "gene", "GeneName", "gene_names", "var_names", "symbol"]:
                if candidate in data.ra:
                    genes_symbol = data.ra[candidate]
                    break
            else:
                raise RuntimeError("No gene-name row attribute found in the Loom file")

            genes_symbol_loc = np.arange(len(genes_symbol))
            median_digests = [crick.tdigest.TDigest() for _ in range(len(genes_symbol_loc))]
            progress = tqdm(total=len(genes_symbol_loc))
            last_view_row = 0

            for (ix, selection, view) in data.scan(items=genes_symbol_loc, axis=0):
                subview = view
                total_counts = subview.ca.total_counts
                subview_norm = subview[:, :] / total_counts * 10_000
                if np.issubdtype(subview_norm.dtype, np.integer):
                    subview_norm = subview_norm.astype(np.float32)

                nonzero_data = np.ma.masked_equal(subview_norm, 0.0).filled(np.nan)
                for i in range(nonzero_data.shape[0]):
                    gene_data = nonzero_data[i, :]
                    valid_data = gene_data[~np.isnan(gene_data)]
                    median_digests[last_view_row + i].update(valid_data)

                progress.update(view.shape[0])
                last_view_row += view.shape[0]
            progress.close()

            median_digest_dict = dict(zip(genes_symbol, median_digests))
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "wb") as f:
                pickle.dump(median_digest_dict, f)

    except Exception as e:

        if os.path.exists(output_path):
            os.remove(output_path)
        raise RuntimeError(f"TDigest summary calculation failed: {e}") from e


def batch_QC(input_root, output_root, log_file, protein_list, miRNA_list, mito_list, core_list, excel_file):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    os.makedirs(os.path.dirname(excel_file), exist_ok=True)
    detailed_logs = []
    organ_summary_list = []
    excel_records = []
    total_samples = 0
    total_failed = 0
    total_digest_failed = 0

    organ_list = [d for d in os.listdir(input_root) if os.path.isdir(os.path.join(input_root, d))]
    for organ in tqdm(organ_list, desc="Organ"):
        organ_path = os.path.join(input_root, organ)
        organ_total, organ_fail = 0, 0
        organ_log = []
        cancer_list = [d for d in os.listdir(organ_path) if os.path.isdir(os.path.join(organ_path, d))]

        for cancer in tqdm(cancer_list, desc=f"Cancer ({organ})", leave=False):
            cancer_path = os.path.join(organ_path, cancer)
            cancer_total, cancer_fail = 0, 0
            sample_logs = []
            sample_files = [f for f in os.listdir(cancer_path) if f.endswith("_count.h5ad")]

            for file in tqdm(sample_files, desc=f"Samples ({cancer})", leave=False):
                sample_name = file.replace("_count.h5ad", "")
                input_path = os.path.join(cancer_path, file)
                sample_output = os.path.join(output_root, organ, cancer, sample_name)
                output_path_h5ad = os.path.join(sample_output, f"{cancer}_{sample_name}_model_QC.h5ad")
                output_path_loom = os.path.join(sample_output, f"{cancer}_{sample_name}_model_QC.loom")
                output_path_median_digest = os.path.join(sample_output, f"{cancer}_{sample_name}_median_digest_dict.pickle")

                cancer_total += 1
                try:
                    adata, error_msg = QC(input_path, protein_list, miRNA_list, mito_list, core_list, output_path_h5ad, output_path_loom)
                    if adata is not None:
                        doublet_info = adata.uns["doublet_filter_summary"]
                        msg = f"Sample {sample_name}: QC completed; cells={adata.n_obs}, genes={adata.n_vars}, doublets removed={doublet_info['doublets_removed']}, expected rate={doublet_info['expected_doublet_rate']:.6f}"
                        try:
                            compute_median_digest(output_path_loom, output_path_median_digest)
                            digest_status = "success"
                            median_msg = f"Sample {sample_name}: TDigest summary completed"
                        except Exception as e:
                            total_digest_failed += 1
                            digest_status = "failed"
                            median_msg = f"Sample {sample_name}: TDigest summary failed: {e}"

                        sample_logs.append(median_msg)
                        excel_records.append({
                            "SampleID": sample_name,
                            "Organ": organ,
                            "Cancer_type": cancer,
                            "Cell_number_after_QC": adata.n_obs,
                            "Gene_number_after_QC": adata.n_vars,
                            "Cells_before_doublet": doublet_info["cells_before"],
                            "Doublets_removed": doublet_info["doublets_removed"],
                            "Expected_doublet_rate": doublet_info["expected_doublet_rate"],
                            "Digest_status": digest_status
                        })
                    else:
                        msg = f"Sample {sample_name}: QC failed: {error_msg}"
                        cancer_fail += 1
                        total_failed += 1
                except Exception as e:
                    msg = f"Sample {sample_name}: QC failed: {e}"
                    cancer_fail += 1
                    total_failed += 1
                sample_logs.append(msg)

            organ_total += cancer_total
            organ_fail += cancer_fail
            organ_log.append(f"Cancer {cancer}: samples={cancer_total}, QC failures={cancer_fail}")
            organ_log.extend(sample_logs)

        total_samples += organ_total
        organ_summary = f"Organ {organ}: samples={organ_total}, QC failures={organ_fail}"
        organ_summary_list.append(organ_summary)
        detailed_logs.append(organ_summary)
        detailed_logs.extend(organ_log)
        if excel_records:
            pd.DataFrame(excel_records).to_excel(excel_file, index=False)

    overview = f"Total samples: {total_samples}; QC failures: {total_failed}; TDigest failures among QC-passed samples: {total_digest_failed}"
    with open(log_file, "w", encoding="utf-8") as f:
        f.write("================ QC Overview ================\n")
        f.write(overview + "\n\n")
        f.write("================ Organ Overview ================\n")
        for line in organ_summary_list:
            f.write(line + "\n")
        f.write("\n================ Detailed Log ================\n")
        for line in detailed_logs:
            f.write(line + "\n")

    print("\n================ QC Overview ================")
    print(overview)
    print("\n================ Organ Overview ================")
    for line in organ_summary_list:
        print(line)
    print("\n================ Detailed Log ================")
    for line in detailed_logs:
        print(line)

    if excel_records:
        pd.DataFrame(excel_records).to_excel(excel_file, index=False)
        print(f"\nQC summary saved to: {excel_file}")
    else:
        print("\nNo QC-passed samples; no Excel summary was generated.")


def load_dict_to_list(pickle_path_dict):
    result = {}
    for key, path in pickle_path_dict.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required gene dictionary not found: {path}")
        with open(path, "rb") as f:
            gene_dict = pickle.load(f)
        result[key] = list(gene_dict.keys())
        print(f"Loaded {key}: {len(result[key])} genes")
    return result


def main():
    gene_lists = load_dict_to_list(PICKLE_PATHS)
    batch_QC(
        input_root=INPUT_ROOT,
        output_root=OUTPUT_ROOT,
        log_file=LOG_FILE,
        protein_list=gene_lists["protein"],
        miRNA_list=gene_lists["miRNA"],
        mito_list=gene_lists["mito"],
        core_list=gene_lists["core"],
        excel_file=EXCEL_FILE
    )


if __name__ == "__main__":
    main()