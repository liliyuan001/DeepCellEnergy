#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Purpose:
Build pathway reference embeddings from selected high-activity cells.

Workflow:
1. Align the selected cell IDs, initial scores, and reference-pool Dataset.
2. Keep each pathway's genes in its selected cells and extract final-layer CLS embeddings.
3. Average the cell embeddings per pathway, L2-normalize each mean, and save nine reference vectors.

Inputs:
- champion_cells_dict.pickle from step 2 and all_cells_energy_scores.pickle from step 1.
- The same unmasked reference-pool Dataset used for initial scoring, in the same row order.
- The pretrained model, token dictionary, gene mapping, EMPK resource, and nine pathway gene lists.

Outputs:
- energy_pathway_emb.pickle in OUTPUT_DATA_DIR, with anchor_dict, pathway_names, and anchor_matrix.
- A timestamped anchor_generation_log_*.txt in OUTPUT_LOG_DIR.

Usage:
- Set REPO_ROOT and WORK_ROOT and use the same pretrained model and resources as cell embedding inference.
- Run on a CUDA-capable machine; pathways are distributed across the visible GPUs.
- Construction uses batch size 64 and dynamic padding without an explicit attention mask; keep these
  settings for comparable resources.
"""

import sys
import pickle
import numpy as np
import torch
import torch.multiprocessing as mp
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from datasets import Dataset as HFDataset, load_from_disk


# ---------- User configuration ----------
REPO_ROOT = Path("Your_Path/DeepCellEnergy")
MODEL_ROOT = REPO_ROOT / "DeepCellEnergy_model"
PRIOR_ROOT = MODEL_ROOT / "prior_knowledge"
WORK_ROOT = Path("Your_Path/DeepCellEnergy_work")
REFERENCE_ROOT = WORK_ROOT / "reference_construction"

PROJECT_ROOT = MODEL_ROOT
PRIOR_EMBEDDING_PATH = PRIOR_ROOT

TOKEN_DICTIONARY_PATH = PRIOR_ROOT / "Dictionary/dict_pickle/gene_token_dict.pickle"
ID_TO_SYMBOL_PATH = PRIOR_ROOT / "Dictionary/dict_pickle/symbol_to_ensemble_dict_reverse.pickle"
SYMBOL_TO_ID_PATH = PRIOR_ROOT / "Dictionary/dict_pickle/symbol_to_ensemble_dict.pickle"
ENERGY_PATH = PRIOR_ROOT / "Energy_knowledge/metabolic_energy_knowledge_768_complete.pickle"
GENESET_DIR = PRIOR_ROOT / "pathway_gene_sets"
CHECKPOINT_PATH = MODEL_ROOT / "DeepCellEnergy_pretrained_model"

CHAMPION_DICT_PATH = REFERENCE_ROOT / "champion_cells/data/champion_cells_dict.pickle"
ALL_SCORES_PATH = REFERENCE_ROOT / "initial_pathway_scores/data/all_cells_energy_scores.pickle"
HF_DATA_PATH = WORK_ROOT / "reference_huggingface_dataset"

OUTPUT_ROOT = REFERENCE_ROOT / "pathway_reference_embeddings"
OUTPUT_DATA_DIR = OUTPUT_ROOT / "data"
OUTPUT_LOG_DIR = OUTPUT_ROOT / "log"
LOG_FILE_PATH = OUTPUT_LOG_DIR / f"anchor_generation_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"


METABOLIC_FILES = [
    "1_Glycolysis.txt", "2_Gluconeogenesis.txt", "3_TCA cycle.txt",
    "4_OXPHOS.txt", "5_Aerobic glycolysis.txt", "6_PPP.txt",
    "7_Pyruvate metabolism.txt", "8_Lipid metabolism.txt", "9_Glutamate and glutamine metabolism.txt"
]


def validate_paths():
    """Check configured paths before importing the local model package."""
    paths = [PROJECT_ROOT, PRIOR_EMBEDDING_PATH, TOKEN_DICTIONARY_PATH, ID_TO_SYMBOL_PATH,
             SYMBOL_TO_ID_PATH, ENERGY_PATH, GENESET_DIR, CHECKPOINT_PATH, CHAMPION_DICT_PATH,
             ALL_SCORES_PATH, HF_DATA_PATH, OUTPUT_ROOT, OUTPUT_DATA_DIR, OUTPUT_LOG_DIR]
    for path in paths:
        if "Your_Path" in str(path) or not path.is_absolute():
            raise ValueError(f"Replace the placeholder with an absolute path: {path}")
    for path in (PROJECT_ROOT, GENESET_DIR, CHECKPOINT_PATH, HF_DATA_PATH):
        if not path.is_dir():
            raise FileNotFoundError(f"Required directory not found: {path}")
    files = [PROJECT_ROOT / "DeepCellEnergy/__init__.py", CHECKPOINT_PATH / "config.json",
             TOKEN_DICTIONARY_PATH, ID_TO_SYMBOL_PATH, SYMBOL_TO_ID_PATH, ENERGY_PATH,
             CHAMPION_DICT_PATH, ALL_SCORES_PATH]
    files.extend(GENESET_DIR / name for name in METABOLIC_FILES)
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")
    weight_files = ("pytorch_model.bin", "model.safetensors", "pytorch_model.bin.index.json", "model.safetensors.index.json")
    if not any((CHECKPOINT_PATH / name).is_file() for name in weight_files):
        raise FileNotFoundError(f"No local model weights or weight index found in {CHECKPOINT_PATH}")
    if len(METABOLIC_FILES) != 9 or len(set(METABOLIC_FILES)) != 9:
        raise ValueError("Provide the nine distinct pathway gene files in the required order.")


def write_log(message):
    """Write the main process log."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text = f"[{timestamp}] {message}"
    print(text, flush=True)
    with LOG_FILE_PATH.open("a", encoding="utf-8") as handle:
        handle.write(text + "\n")


def load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


class ChampionDataset(Dataset):
    def __init__(self, data_list):
        self.data = data_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def inference_collate_fn(batch):
    """Retain the original dynamic padding with token ID 0 and value 0.0."""
    max_len = max(len(item["input_ids"]) for item in batch)
    batch_input_ids = []
    batch_values = []
    for item in batch:
        pad_len = max_len - len(item["input_ids"])
        batch_input_ids.append(item["input_ids"] + [0] * pad_len)
        batch_values.append(item["values"] + [0.0] * pad_len)
    return torch.tensor(batch_input_ids, dtype=torch.long), torch.tensor(batch_values, dtype=torch.float32)


def load_resources_local():
    """Build the token-aligned EMPK tensor using the original mapping logic."""
    token_dictionary = load_pickle(TOKEN_DICTIONARY_PATH)
    symbol2ensembl = load_pickle(SYMBOL_TO_ID_PATH)
    id2symbol = load_pickle(ID_TO_SYMBOL_PATH)
    energy_embeds = load_pickle(ENERGY_PATH)

    if not all(isinstance(item, dict) and item for item in (token_dictionary, symbol2ensembl, id2symbol, energy_embeds)):
        raise ValueError("The token, gene mapping, and EMPK resources must be nonempty dictionaries.")
    token_ids = list(token_dictionary.values())
    if any(not isinstance(tid, (int, np.integer)) for tid in token_ids):
        raise ValueError("Token IDs must be integers.")
    if sorted(token_ids) != list(range(len(token_dictionary))) or token_dictionary.get("<pad>") != 0:
        raise ValueError("Token IDs must be unique and contiguous from 0, with <pad> ID 0.")
    for symbol, vector in energy_embeds.items():
        array = np.asarray(vector)
        if array.shape != (768,) or not np.isfinite(array).all():
            raise ValueError(f"Invalid EMPK vector for {symbol}; expected 768 finite values.")

    token2vec = {}
    for gene, token_id in token_dictionary.items():
        if gene not in ["<pad>", "<mask>", "<cls>", "<eos>"] and "ENSG" in gene:
            symbol = id2symbol.get(gene)
            token2vec[token_id] = energy_embeds[symbol] if symbol and symbol in energy_embeds else np.zeros(768)
        else:
            token2vec[token_id] = np.zeros(768)

    energy_tensor = torch.as_tensor(np.stack([token2vec[k] for k in sorted(token2vec)]), dtype=torch.float32)
    return token_dictionary, symbol2ensembl, energy_tensor


def get_allowed_tokens(filename, symbol2ensembl, token_dictionary):
    """Read a whitespace-separated gene list and map its symbols to tokens."""
    file_path = GENESET_DIR / filename
    if not file_path.is_file():
        raise FileNotFoundError(f"Pathway gene list not found: {file_path}")

    allowed_tokens = set()
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            for symbol in line.strip().split():
                ens_id = symbol2ensembl.get(symbol) or symbol2ensembl.get(symbol.upper())
                if ens_id:
                    token_id = token_dictionary.get(ens_id)
                    if token_id:
                        allowed_tokens.add(token_id)
    if not allowed_tokens:
        raise ValueError(f"No pathway genes mapped to token IDs for {filename}.")
    return allowed_tokens


def prepare_reference_cells(hf_dataset, cell_indices, expected_ids, allowed_token_set):
    """Filter pathway genes without changing selected-cell or gene order."""
    if not cell_indices or len(cell_indices) != len(expected_ids):
        raise ValueError("Reference cell indices and IDs must be nonempty and aligned.")

    processed_data = []
    total_hits = 0
    no_hit_cells = 0
    for idx, expected_id in zip(cell_indices, expected_ids):
        row = hf_dataset[int(idx)]
        raw_ids = row["input_ids"]
        raw_vals = row["values"]
        if row["cell_id"] != expected_id:
            raise ValueError(f"Dataset row {idx} does not match reference cell {expected_id}.")
        if not raw_ids or len(raw_ids) != len(raw_vals):
            raise ValueError(f"Empty or mismatched input_ids/values for cell {expected_id}.")
        if not np.isfinite(raw_vals).all():
            raise ValueError(f"Non-finite expression values for cell {expected_id}.")

        compact_ids = []
        compact_vals = []
        for token_id, value in zip(raw_ids, raw_vals):
            if token_id in allowed_token_set:
                compact_ids.append(token_id)
                compact_vals.append(value)
        total_hits += len(compact_ids)

        if not compact_ids:
            compact_ids = [0]
            compact_vals = [0.0]
            no_hit_cells += 1
        processed_data.append({"input_ids": compact_ids, "values": compact_vals, "cell_id": row["cell_id"]})

    if total_hits == 0:
        raise ValueError("No selected reference cell contains genes from this pathway.")
    return processed_data, total_hits, no_hit_cells


def process_pathway_task(args):
    """Construct one pathway reference embedding on the assigned GPU."""
    filename, cell_indices, expected_ids, gpu_id = args
    base_key = filename.replace(".txt", "").split("_", 1)[-1]
    device = torch.device(f"cuda:{gpu_id}")

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from DeepCellEnergy import BertForMaskedLM

    token_dictionary, symbol2ensembl, energy_tensor = load_resources_local()
    knowledges = {"energy_knowledge": energy_tensor}

    model = BertForMaskedLM.from_pretrained(
        str(CHECKPOINT_PATH),
        knowledges=knowledges,
        ignore_mismatched_sizes=True
    ).to(device).eval()

    if not getattr(model.config, "use_cls_token", False):
        raise ValueError("The checkpoint must enable use_cls_token=True for CLS extraction.")
    if model.config.hidden_size != 768 or model.config.vocab_size != len(token_dictionary):
        raise ValueError("The checkpoint dimensions do not match the 768-dimensional reference resources.")

    hf_dataset = load_from_disk(str(HF_DATA_PATH))
    allowed_token_set = get_allowed_tokens(filename, symbol2ensembl, token_dictionary)
    processed_data, total_hits, no_hit_cells = prepare_reference_cells(hf_dataset, cell_indices, expected_ids, allowed_token_set)

    dataset = ChampionDataset(processed_data)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=inference_collate_fn)
    embeddings_accumulator = []
    with torch.no_grad():
        for batch_ids, batch_vals in tqdm(dataloader, desc=f"GPU {gpu_id}: {base_key}", position=gpu_id, leave=False):
            batch_ids = batch_ids.to(device)
            batch_vals = batch_vals.to(device)

            output = model.bert(input_ids=batch_ids, values=batch_vals)
            cls_emb = output.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings_accumulator.append(cls_emb)

    all_embeddings = np.concatenate(embeddings_accumulator, axis=0)
    if all_embeddings.shape != (len(cell_indices), 768) or not np.isfinite(all_embeddings).all():
        raise ValueError(f"Invalid CLS embeddings for {base_key}.")

    mean_vector = np.mean(all_embeddings, axis=0)
    norm_val = np.linalg.norm(mean_vector)
    if not np.isfinite(norm_val) or norm_val <= 0:
        raise ValueError(f"Invalid reference vector norm for {base_key}.")
    final_anchor = mean_vector / norm_val

    return {
        "name": base_key, "vector": final_anchor, "norm": float(norm_val),
        "avg_hits": total_hits / len(cell_indices), "max_hits": len(allowed_token_set),
        "no_hit_cells": no_hit_cells, "count": len(cell_indices), "status": "success"
    }


def process_gpu_tasks(gpu_id, grouped_tasks, shared_results):
    """Keep each spawned process on one GPU and process its pathways sequentially."""
    torch.cuda.set_device(gpu_id)
    for filename, cell_indices, expected_ids in grouped_tasks[gpu_id]:
        result = process_pathway_task((filename, cell_indices, expected_ids, gpu_id))
        shared_results[result["name"]] = result


def prepare_tasks(gpu_count):
    """Verify score-to-Dataset alignment and group pathways by GPU."""
    champion_data = load_pickle(CHAMPION_DICT_PATH)
    all_scores_data = load_pickle(ALL_SCORES_PATH)
    if not isinstance(champion_data, dict) or not isinstance(champion_data.get("champions"), dict):
        raise ValueError("The reference cell file must contain a champions dictionary.")
    if not isinstance(all_scores_data, dict) or not {"cell_ids", "scores", "pathway_names"}.issubset(all_scores_data):
        raise ValueError("The score file must contain cell_ids, scores, and pathway_names.")

    champions_dict = champion_data["champions"]
    ordered_names = [name.replace(".txt", "").split("_", 1)[-1] for name in METABOLIC_FILES]
    all_cell_ids = list(all_scores_data["cell_ids"])
    score_pathways = list(all_scores_data["pathway_names"])
    if not all_cell_ids or len(set(all_cell_ids)) != len(all_cell_ids):
        raise ValueError("The score file must contain nonempty, unique cell IDs.")
    if len(score_pathways) != 9 or set(score_pathways) != set(ordered_names):
        raise ValueError("The score file must contain the nine expected pathways.")
    if np.shape(all_scores_data["scores"]) != (len(all_cell_ids), 9):
        raise ValueError("The score matrix dimensions do not match its cell IDs and pathways.")
    if set(champions_dict) != set(ordered_names):
        raise ValueError("The champions dictionary must contain all nine expected pathways.")

    hf_dataset = load_from_disk(str(HF_DATA_PATH))
    if not isinstance(hf_dataset, HFDataset):
        raise TypeError("HF_DATA_PATH must contain one Dataset, not a DatasetDict.")
    if hf_dataset.format.get("type") is not None:
        raise ValueError("Use a reference Dataset saved in the default Python output format.")
    if not {"input_ids", "values", "cell_id"}.issubset(hf_dataset.column_names):
        raise ValueError("The Dataset must contain input_ids, values, and cell_id.")
    if len(hf_dataset) != len(all_cell_ids) or list(hf_dataset["cell_id"]) != all_cell_ids:
        raise ValueError("Dataset cell IDs and row order must match the initial score file exactly.")

    id_to_idx = {cell_id: i for i, cell_id in enumerate(all_cell_ids)}
    grouped_tasks = [[] for _ in range(min(gpu_count, len(METABOLIC_FILES)))]
    for idx, filename in enumerate(METABOLIC_FILES):
        name = ordered_names[idx]
        selected_ids = list(champions_dict[name])
        if not selected_ids or len(set(selected_ids)) != len(selected_ids):
            raise ValueError(f"Reference cell IDs for {name} must be nonempty and unique.")
        missing = [cell_id for cell_id in selected_ids if cell_id not in id_to_idx]
        if missing:
            raise ValueError(f"{name}: {len(missing)} reference cell IDs are missing from the score file.")

        cell_indices = [id_to_idx[cell_id] for cell_id in selected_ids]
        assigned_gpu = idx % len(grouped_tasks)
        grouped_tasks[assigned_gpu].append((filename, cell_indices, selected_ids))
        write_log(f"Task prepared: {name} | Cells: {len(selected_ids)} | GPU: {assigned_gpu}")
    return grouped_tasks, ordered_names


def main():
    validate_paths()
    OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    write_log("=== Starting Pathway Reference Embedding Construction ===")

    gpu_count = torch.cuda.device_count()
    if gpu_count == 0:
        raise RuntimeError("This template requires an available CUDA device.")
    write_log(f"Available GPUs: {gpu_count}")
    write_log(f"Checkpoint: {CHECKPOINT_PATH}")
    write_log(f"Reference Dataset: {HF_DATA_PATH}")

    grouped_tasks, ordered_names = prepare_tasks(gpu_count)
    context = mp.get_context("spawn")
    with context.Manager() as manager:
        shared_results = manager.dict()
        mp.spawn(process_gpu_tasks, args=(grouped_tasks, shared_results), nprocs=len(grouped_tasks), join=True)
        results = dict(shared_results)

    if set(results) != set(ordered_names):
        raise RuntimeError("Reference embedding construction did not complete for all nine pathways.")

    final_anchor_dict = {}
    for name in ordered_names:
        result = results[name]
        vector = np.asarray(result["vector"])
        if vector.shape != (768,) or not np.isfinite(vector).all() or np.linalg.norm(vector) <= 0:
            raise ValueError(f"Invalid reference embedding for {name}.")
        final_anchor_dict[name] = vector
        write_log(f"{name} | Cells: {result['count']} | Mean norm: {result['norm']:.4f} | Avg hits: {result['avg_hits']:.1f}/{result['max_hits']} | No-hit cells: {result['no_hit_cells']}")

    save_data = {
        "anchor_dict": final_anchor_dict,
        "pathway_names": ordered_names,
        "anchor_matrix": np.array([final_anchor_dict[name] for name in ordered_names])
    }
    save_path = OUTPUT_DATA_DIR / "energy_pathway_emb.pickle"
    with save_path.open("wb") as handle:
        pickle.dump(save_data, handle)
    write_log(f"Reference embeddings saved to {save_path}")
    write_log("Done.")


if __name__ == "__main__":
    main()