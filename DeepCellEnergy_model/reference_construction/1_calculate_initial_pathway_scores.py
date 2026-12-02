#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Purpose:
Calculate initial pathway scores for high-activity reference-cell selection.

Workflow:
1. Map the nine pathway gene lists to the supplied vocabulary.
2. Sum the supplied expression values of retained pathway genes for each reference-pool cell.
3. Save the score matrix and distribution plots before selecting reference cells.

Inputs:
- A prepared, unmasked reference-pool Dataset with input_ids, values, and unique cell_id values.
- Matching symbol-to-Ensembl and token dictionaries, plus the nine pathway gene lists.

Outputs:
- all_cells_energy_scores.pickle with scores, cell_ids, and pathway_names in OUTPUT_BASE_DIR/data.
- Pathway distribution plots in OUTPUT_PLOT_DIR and a timestamped log in OUTPUT_LOG_DIR.

Usage:
- Set REPO_ROOT and WORK_ROOT; set HF_DATA_PATH to the prepared reference-pool Dataset.
- Use the same Dataset and row order in 3_build_pathway_reference_embeddings.py.
"""

import pickle
import multiprocessing as mp
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import Dataset, load_from_disk
from tqdm import tqdm


# ---------- User configuration ----------
REPO_ROOT = Path("Your_Path/DeepCellEnergy")
MODEL_ROOT = REPO_ROOT / "DeepCellEnergy_model"
PRIOR_ROOT = MODEL_ROOT / "prior_knowledge"
WORK_ROOT = Path("Your_Path/DeepCellEnergy_work")
REFERENCE_ROOT = WORK_ROOT / "reference_construction"

SYMBOL_TO_ENSEMBL_PATH = PRIOR_ROOT / "Dictionary/dict_pickle/symbol_to_ensemble_dict.pickle"
GENE_TOKEN_DICT_PATH = PRIOR_ROOT / "Dictionary/dict_pickle/gene_token_dict.pickle"
GENESET_DIR = PRIOR_ROOT / "pathway_gene_sets"
HF_DATA_PATH = WORK_ROOT / "reference_huggingface_dataset"

OUTPUT_BASE_DIR = REFERENCE_ROOT / "initial_pathway_scores"
OUTPUT_PLOT_DIR = OUTPUT_BASE_DIR / "data"
OUTPUT_LOG_DIR = OUTPUT_BASE_DIR / "log"
OUTPUT_SCORE_FILE = OUTPUT_BASE_DIR / "data/all_cells_energy_scores.pickle"
LOG_FILE = OUTPUT_LOG_DIR / f"initial_score_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

METABOLIC_FILES = [
    "1_Glycolysis.txt", "2_Gluconeogenesis.txt", "3_TCA cycle.txt",
    "4_OXPHOS.txt", "5_Aerobic glycolysis.txt", "6_PPP.txt",
    "7_Pyruvate metabolism.txt", "8_Lipid metabolism.txt", "9_Glutamate and glutamine metabolism.txt"
]

# Retain the original CPU and chunk-size settings; adjust to available resources.
NUM_PROCESSES = max(1, mp.cpu_count() - 2)
CHUNK_SIZE = 10000


def validate_paths():
    """Check input locations without creating output directories."""
    configured = {
        "SYMBOL_TO_ENSEMBL_PATH": SYMBOL_TO_ENSEMBL_PATH,
        "GENE_TOKEN_DICT_PATH": GENE_TOKEN_DICT_PATH,
        "GENESET_DIR": GENESET_DIR,
        "HF_DATA_PATH": HF_DATA_PATH,
        "OUTPUT_BASE_DIR": OUTPUT_BASE_DIR,
    }
    for name, path in configured.items():
        if "Your_Path" in str(path) or not path.is_absolute():
            raise ValueError(f"Set {name} to an absolute path before running: {path}")

    for path in (GENESET_DIR, HF_DATA_PATH):
        if not path.is_dir():
            raise FileNotFoundError(f"Required directory not found: {path}")

    required_files = [SYMBOL_TO_ENSEMBL_PATH, GENE_TOKEN_DICT_PATH]
    required_files.extend(GENESET_DIR / name for name in METABOLIC_FILES)
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    if len(METABOLIC_FILES) != 9:
        raise ValueError("Provide the nine pathway gene lists in the required order.")
    if not isinstance(NUM_PROCESSES, int) or NUM_PROCESSES < 1:
        raise ValueError("NUM_PROCESSES must be a positive integer.")
    if not isinstance(CHUNK_SIZE, int) or CHUNK_SIZE < 1:
        raise ValueError("CHUNK_SIZE must be a positive integer.")


def log(message):
    """Write a timestamped message to the console and log file."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text = f"[{timestamp}] {message}"
    print(text, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as handle:
        handle.write(text + "\n")


def load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def get_pathway_tokens(gene_files, symbol2ens, gene2token):
    """Map pathway gene symbols to unique gene token IDs."""
    pathway_tokens = {}
    for file_name in gene_files:
        pathway_name = file_name.replace(".txt", "").split("_", 1)[-1]
        file_path = GENESET_DIR / file_name
        if not file_path.is_file():
            raise FileNotFoundError(f"Pathway gene list not found: {file_path}")

        valid_tokens = set()
        symbols = set()
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                for symbol in line.strip().split():
                    symbols.add(symbol)
                    ens_id = symbol2ens.get(symbol) or symbol2ens.get(symbol.upper())
                    if ens_id:
                        token_id = gene2token.get(ens_id)
                        if token_id:
                            valid_tokens.add(token_id)

        if not valid_tokens:
            raise ValueError(f"No pathway genes mapped to token IDs for {pathway_name}.")
        if pathway_name in pathway_tokens:
            raise ValueError(f"Duplicate pathway name: {pathway_name}")

        pathway_tokens[pathway_name] = valid_tokens
        log(f"{pathway_name}: {len(symbols)} unique symbols; {len(valid_tokens)} mapped gene tokens.")

    return pathway_tokens


def worker_compute_chunk(args):
    """Score one Dataset slice and return its scores and cell IDs."""
    start_idx, end_idx, hf_path, pathway_tokens_dict, pad_token_id = args
    dataset = load_from_disk(hf_path)
    batch = dataset[start_idx:end_idx]

    batch_input_ids = batch["input_ids"]
    batch_values = batch["values"]
    batch_cell_ids = batch["cell_id"]
    pathway_names = list(pathway_tokens_dict.keys())
    chunk_scores = np.zeros((len(batch_input_ids), len(pathway_names)), dtype=np.float32)

    for i in range(len(batch_input_ids)):
        ids = list(batch_input_ids[i])
        vals = batch_values[i]
        cell_id = batch_cell_ids[i]

        if not ids or len(ids) != len(vals):
            raise ValueError(f"Empty or mismatched input_ids/values for cell {cell_id}.")

        cell_map = dict(zip(ids, vals))

        padding_count = ids.count(pad_token_id)
        unique_padding_count = int(pad_token_id in cell_map)
        if len(ids) - padding_count != len(cell_map) - unique_padding_count:
            raise ValueError(f"Repeated non-padding token IDs for cell {cell_id}.")

        for p_idx, p_name in enumerate(pathway_names):
            target_tokens = pathway_tokens_dict[p_name]
            score = 0.0
            for token_id in target_tokens:
                if token_id in cell_map:
                    score += cell_map[token_id]
            chunk_scores[i, p_idx] = score

    if not np.isfinite(chunk_scores).all():
        raise ValueError(f"Non-finite pathway scores in Dataset rows {start_idx}:{end_idx}.")

    return chunk_scores, batch_cell_ids


def plot_distribution(scores, pathway_name):
    """Plot diagnostic percentiles; reference-cell selection is a separate step."""
    scores = np.array(scores)
    plt.figure(figsize=(10, 6))
    sns.histplot(scores, bins=100, kde=True, color="skyblue", stat="density", alpha=0.6)

    thresholds = {
        "Top 5%": np.percentile(scores, 95),
        "Top 1%": np.percentile(scores, 99),
        "Top 0.01%": np.percentile(scores, 99.99)
    }
    colors = {"Top 5%": "green", "Top 1%": "orange", "Top 0.01%": "red"}
    y_lim = plt.ylim()[1]

    for label, value in thresholds.items():
        plt.axvline(x=value, color=colors[label], linestyle="--", linewidth=1.5, label=f"{label}: {value:.2f}")
        plt.text(value, y_lim * 0.8, f"{value:.1f}", color=colors[label], rotation=90, verticalalignment="bottom")

    plt.title(f"Initial Pathway Score Distribution: {pathway_name}\n(Sum of Supplied Standardized Values)", fontsize=14)
    plt.xlabel("Initial pathway score", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    plt.savefig(OUTPUT_PLOT_DIR / f"{pathway_name}_density_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()
    return thresholds


def main():
    validate_paths()
    OUTPUT_PLOT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log("Starting initial pathway scoring for reference cell selection.")

    symbol2ens = load_pickle(SYMBOL_TO_ENSEMBL_PATH)
    gene2token = load_pickle(GENE_TOKEN_DICT_PATH)
    if not isinstance(symbol2ens, dict) or not isinstance(gene2token, dict):
        raise TypeError("The gene mapping and token dictionary must be dictionaries.")
    if gene2token.get("<pad>") != 0:
        raise ValueError("Use the matching DeepCellEnergy dictionary with <pad> ID 0.")

    pathway_tokens = get_pathway_tokens(METABOLIC_FILES, symbol2ens, gene2token)
    pathway_names = list(pathway_tokens.keys())

    dataset = load_from_disk(str(HF_DATA_PATH))
    if not isinstance(dataset, Dataset):
        raise TypeError("HF_DATA_PATH must contain one Dataset, not a DatasetDict.")
    if dataset.format.get("type") is not None:
        raise ValueError("Save the reference Dataset in the default Python output format.")
    missing_columns = {"input_ids", "values", "cell_id"}.difference(dataset.column_names)
    if missing_columns:
        raise ValueError(f"Missing Dataset columns: {sorted(missing_columns)}")

    total_cells = len(dataset)
    if total_cells == 0:
        raise ValueError("The reference Dataset is empty.")
    log(f"Reference cells: {total_cells}; pathways: {len(pathway_names)}.")

    chunks = []
    for start_idx in range(0, total_cells, CHUNK_SIZE):
        end_idx = min(start_idx + CHUNK_SIZE, total_cells)
        chunks.append((start_idx, end_idx, str(HF_DATA_PATH), pathway_tokens, gene2token["<pad>"]))

    num_processes = min(NUM_PROCESSES, len(chunks))
    log(f"Using {num_processes} CPU workers for {len(chunks)} chunks.")

    all_scores_matrix = []
    all_cell_ids = []
    with mp.Pool(processes=num_processes) as pool:
        results = pool.imap(worker_compute_chunk, chunks)
        for chunk_scores, chunk_ids in tqdm(results, total=len(chunks), desc="Initial pathway scoring"):
            all_scores_matrix.append(chunk_scores)
            all_cell_ids.extend(chunk_ids)

    final_score_matrix = np.vstack(all_scores_matrix)
    if final_score_matrix.shape != (total_cells, len(pathway_names)) or len(all_cell_ids) != total_cells:
        raise RuntimeError("The score matrix and cell ID dimensions do not match the Dataset.")
    if len(set(all_cell_ids)) != len(all_cell_ids):
        raise ValueError("Reference Dataset cell_id values must be unique.")
    
    save_data = {
        "scores": final_score_matrix,
        "cell_ids": all_cell_ids,
        "pathway_names": pathway_names
    }
    with OUTPUT_SCORE_FILE.open("wb") as handle:
        pickle.dump(save_data, handle)
    log(f"Initial scores saved to {OUTPUT_SCORE_FILE}.")

    for index, name in enumerate(pathway_names):
        scores = final_score_matrix[:, index]
        thresholds = plot_distribution(scores, name)
        log(f"{name}: Max={np.max(scores):.4f}; Mean={np.mean(scores):.4f}.")
        log(f"Top 5%={thresholds['Top 5%']:.4f}; Top 1%={thresholds['Top 1%']:.4f}; Top 0.01%={thresholds['Top 0.01%']:.4f}.")

    log("Initial pathway scoring and distribution plots completed.")


if __name__ == "__main__":
    main()