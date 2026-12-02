#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Purpose:
Normalize gene expression and construct ranked DeepCellEnergy inputs.

Workflow:
1. Keep genes in the model vocabulary and scale each cell's retained counts to 10000.
2. Divide by the corresponding gene medians, apply log2(1 + x), and rank expressed genes.
3. Keep up to 2048 genes per cell, zero-pad the sequences, and save the model inputs.

Inputs:
- Merged count matrix from 4_merge_qc_datasets.py, with Ensembl IDs in var_names.
- Matching gene_token_dict.pickle and detected_gene_median_dict.pickle.

Outputs:
- normalized_qc_data.h5ad under h5ad_save_path.
- A Hugging Face Dataset and sorted_length.pickle under hf_save_path; lengths follow Dataset row
  order.
- normalize_all_log.txt under LOG_PATH.

Usage:
- Set REPO_ROOT and WORK_ROOT; the default median dictionary is paired with the published model.
- Use the saved Dataset for training or inference and the paired H5AD for cell matching.
"""

import os
import pickle
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import tqdm
from datasets import Dataset, Features, Sequence, Value
from datetime import datetime
import time
from pathlib import Path

# ---------- User configuration ----------
REPO_ROOT = Path("Your_Path/DeepCellEnergy")
MODEL_ROOT = REPO_ROOT / "DeepCellEnergy_model"
PRIOR_ROOT = MODEL_ROOT / "prior_knowledge"
WORK_ROOT = Path("Your_Path/DeepCellEnergy_work")

h5ad_path = WORK_ROOT / "merged_data/all_merged_data.h5ad"
gene_token_path = PRIOR_ROOT / "Dictionary/dict_pickle/gene_token_dict.pickle"
median_dict_path = PRIOR_ROOT / "Dictionary/dict_gene_median/detected_gene_median_dict.pickle"
h5ad_save_path = WORK_ROOT / "model_input/h5ad_data"
hf_save_path = WORK_ROOT / "model_input/hf_data"
LOG_PATH = WORK_ROOT / "model_input/logs"
LOG_PATH_file = LOG_PATH / "normalize_all_log.txt"

def log(message):
    with open(LOG_PATH_file, 'a', encoding='utf-8') as f:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_msg = f"[{now}] {message}"
        print(log_msg)
        f.write(log_msg + "\n")


def load_gene_token_dict(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def filter_genes_by_token(adata, token_dict):
    log("Step 1: Filtering genes by token dictionary...")
    if adata.is_view:
        adata = adata.copy()
    gene_ids = adata.var.index.to_list()
    mapped = [gene if gene in token_dict else 'delete' for gene in gene_ids]
    adata.var['gene_ids'] = adata.var.index
    adata.var.index = mapped
    log(f"Cells: {len(adata.obs)}")
    log(f"Genes before token filtering: {len(adata.var)}")
    adata = adata[:, ~(adata.var.index == "delete")]
    log(f"Remaining genes: {adata.shape[1]}")
    return adata


def normalize(adata, dict_path, Parmerters):
    log("Step 2: Normalizing matrix...")
    if adata.is_view:
        adata = adata.copy()

    matrix_a = sp.csr_matrix(adata.X)
    with open(dict_path, 'rb') as f:
        dict_gene = pickle.load(f)

    gene_list_t = adata.var.index.to_list()
    gene_nonzero_t = []

    for i in tqdm.tqdm(gene_list_t, desc="Building gene_nonzero_t"):
        if i in dict_gene:
            gene_nonzero_t.append(dict_gene[i])
        else:
            gene_nonzero_t.append(1) 

    gene_nonzero_t = np.array(gene_nonzero_t)

    per_cell_nonzero_sum = np.asarray(matrix_a.sum(axis=1)).flatten()
    inverse_counts = np.zeros(per_cell_nonzero_sum.shape, dtype=np.float64)
    np.divide(1.0, per_cell_nonzero_sum, out=inverse_counts, where=per_cell_nonzero_sum > 0)

    gene_nonzero_t_sparse = sp.diags(1 / gene_nonzero_t)
    subview_norm_array = matrix_a.multiply(inverse_counts[:, None])
    subview_norm_array = subview_norm_array.multiply(Parmerters).dot(gene_nonzero_t_sparse).tocsr()

    subview_norm_array.data = np.nan_to_num(subview_norm_array.data)
    subview_norm_array.eliminate_zeros()
    adata.X = subview_norm_array
    return adata


def log1p_transform(adata):
    log("Step 3: Applying log2(1 + x) transformation...")
    if adata.is_view:
        adata = adata.copy()
    sc.pp.log1p(adata, base=2)
    return adata


def rank_genes(adata, token_dict, top_k=2048):
    log("Step 4: Ranking genes by expression...")
    if adata.is_view:
        adata = adata.copy()

    input_ids = np.zeros((adata.shape[0], top_k), dtype=np.int32)
    values = np.zeros((adata.shape[0], top_k), dtype=np.float32)
    lengths = []

    gene_ids = adata.var.index.to_list()
    for i in tqdm.tqdm(range(adata.shape[0]), desc="Ranking"):
        row = adata.X[i]
        indices = row.indices
        data = row.data
        sorted_idx = np.argsort(-data)
        sorted_indices = indices[sorted_idx]
        sorted_values = data[sorted_idx]

        genes = [gene_ids[j] for j in sorted_indices]
        tokens = [token_dict.get(g, 0) for g in genes]
        val_list = sorted_values.tolist()

        length = min(top_k, len(tokens))
        input_ids[i, :length] = tokens[:length]
        values[i, :length] = val_list[:length]
        lengths.append(length)

    return input_ids, lengths, values


def to_hf_dataset(input_ids, lengths, values, species, cell_ids, n_cells):
    log("Step 5: Converting to Hugging Face Dataset...")
    species_int = 0 if species == "human" else 1
    species_arr = [[species_int]] * n_cells
    length_arr = [[l] for l in lengths]

    dataset_dict = {
        'input_ids': [],
        'values': [],
        'length': [],
        'species': [],
        'cell_id': []
    }

    with tqdm.tqdm(total=n_cells, desc="Creating dataset") as pbar:
        for i in range(n_cells):
            dataset_dict['input_ids'].append(input_ids[i])
            dataset_dict['values'].append(values[i])
            dataset_dict['length'].append(length_arr[i])
            dataset_dict['species'].append(species_arr[i])
            dataset_dict['cell_id'].append(cell_ids[i])
            pbar.update(1)

    features = Features({
        'input_ids': Sequence(Value('int32')),
        'values': Sequence(Value('float32')),
        'length': Sequence(Value('int16')),
        'species': Sequence(Value('int16')),
        'cell_id': Value('string')
    })
    dataset = Dataset.from_dict(dataset_dict, features=features)
    return dataset


def save_to_disk(dataset, lengths, hf_save_path):
    log(f"Step 6: Saving dataset to {hf_save_path} ...")
    os.makedirs(hf_save_path, exist_ok=True)
    dataset.save_to_disk(hf_save_path)

    with open(os.path.join(hf_save_path, 'sorted_length.pickle'), 'wb') as f:
        pickle.dump(lengths, f)
    log("Finished saving.")


def main():
    os.makedirs(LOG_PATH, exist_ok=True)
    log("=== Starting preprocessing pipeline ===")
    start_time = time.time()

    adata = sc.read_h5ad(h5ad_path)
    gene_token_dict = load_gene_token_dict(gene_token_path)

    adata = filter_genes_by_token(adata, gene_token_dict)
    adata = normalize(adata, median_dict_path, Parmerters=1e4)
    adata = log1p_transform(adata)

    os.makedirs(h5ad_save_path, exist_ok=True)
    qc_h5ad_path = os.path.join(h5ad_save_path, "normalized_qc_data.h5ad")
    adata.write_h5ad(qc_h5ad_path)
    log(f"Saved normalized AnnData to {qc_h5ad_path}")

    input_ids, lengths, values = rank_genes(adata, gene_token_dict)
    cell_ids = adata.obs_names.tolist()
    dataset = to_hf_dataset(input_ids, lengths, values, "human", cell_ids, adata.shape[0])
    save_to_disk(dataset, lengths, hf_save_path)

    end_time = time.time()
    log(f"Total wall time: {(end_time - start_time) / 60:.2f} minutes")
    log("=== Pipeline finished successfully ===")


if __name__ == "__main__":
    main()