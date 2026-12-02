#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Purpose:
Calculate corpus-wide gene medians from sample-level TDigest summaries.

Workflow:
1. Collect the TDigest files produced by 2_quality_control.py.
2. Merge each core gene's nonzero normalized-expression distributions and query their 0.5 quantile.
3. Save the merged digests, median dictionaries, and sample-processing log.

Inputs:
- QC_DATA_ROOT/organ/cancer/sample/cancer_sample_median_digest_dict.pickle.
- core.pickle containing the retained Ensembl gene IDs.

Outputs:
- total_gene_tdigest_dict.pickle, total_gene_median_dict.pickle, and
  detected_gene_median_dict.pickle in SAVE_DIR.
- merge_median_digest_log.txt in LOG_DIR.

Usage:
- Set REPO_ROOT and WORK_ROOT to the same locations used for QC.
- Use these medians for a new training corpus by selecting the resulting
  detected_gene_median_dict.pickle in step 5.
"""

import os
import crick
import pickle
import math
from tqdm import tqdm
from collections import defaultdict
from pathlib import Path

# ---------- User configuration ----------
REPO_ROOT = Path("Your_Path/DeepCellEnergy")
MODEL_ROOT = REPO_ROOT / "DeepCellEnergy_model"
PRIOR_ROOT = MODEL_ROOT / "prior_knowledge"
WORK_ROOT = Path("Your_Path/DeepCellEnergy_work")

CORE_DICT_PATH = PRIOR_ROOT / "Dictionary/dict_pickle/ensemble/core.pickle"
QC_DATA_ROOT = WORK_ROOT / "pretraining_QC/data"
SAVE_DIR = WORK_ROOT / "pretraining_gene_medians/data"
LOG_DIR = WORK_ROOT / "pretraining_gene_medians/logs"
LOG_FILE = LOG_DIR / "merge_median_digest_log.txt"

def merge_digest(dict_key_ensembl_id, dict_value_tdigest, new_tdigest_dict):
    """Retain the original in-place merge and missing-gene behavior."""
    new_gene_tdigest = new_tdigest_dict.get(dict_key_ensembl_id)
    if new_gene_tdigest is not None:
        dict_value_tdigest.merge(new_gene_tdigest)
        return dict_value_tdigest
    elif new_gene_tdigest is None:
        return dict_value_tdigest


def write_merge_log(sample_log_info, success_count, fail_count, n_files):
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write("[Overview]\n")
        f.write(f"Files found: {n_files}\n")
        f.write(f"Files processed: {success_count + fail_count}\n")
        f.write(f"Successful: {success_count}\n")
        f.write(f"Failed: {fail_count}\n")
        f.write("\n[Sample Details]\n\n")
        for cancer in sorted(sample_log_info.keys()):
            f.write(f"{cancer}:\n")
            for sample, status, message in sample_log_info[cancer]:
                if status == "success":
                    f.write(f"  {sample}: success\n")
                else:
                    f.write(f"  {sample}: failed ({message})\n")
            f.write("\n")


def main():
    os.makedirs(LOG_DIR, exist_ok=True)

    
    with open(CORE_DICT_PATH, "rb") as f:
        gene_info = pickle.load(f)
    func_gene_list = list(gene_info.keys())
    median_digests = [crick.tdigest.TDigest() for _ in range(len(func_gene_list))]
    total_tdigest_dict = dict(zip(func_gene_list, median_digests))

    digest_file_list = []
    for organ in os.listdir(QC_DATA_ROOT):
        organ_path = os.path.join(QC_DATA_ROOT, organ)
        if not os.path.isdir(organ_path):
            continue
        for cancer in os.listdir(organ_path):
            cancer_path = os.path.join(organ_path, cancer)
            if not os.path.isdir(cancer_path):
                continue
            for sample in os.listdir(cancer_path):
                sample_path = os.path.join(cancer_path, sample)
                if not os.path.isdir(sample_path):
                    continue
                expected_filename = f"{cancer}_{sample}_median_digest_dict.pickle"
                full_path = os.path.join(sample_path, expected_filename)
                if os.path.exists(full_path):
                    digest_file_list.append((cancer, sample, full_path))

    if not digest_file_list:
        raise FileNotFoundError(f"No sample TDigest files found under {QC_DATA_ROOT}")
    print(f"Found {len(digest_file_list)} sample TDigest files. Starting merge...")

    sample_log_info = defaultdict(list)
    success_count = 0
    fail_count = 0

    for cancer, sample, file_path in tqdm(digest_file_list, desc="Merging median digests"):
        try:
            with open(file_path, "rb") as fp:
                tdigest_dict = pickle.load(fp)
            if not isinstance(tdigest_dict, dict):
                raise ValueError(f"Loaded object is not a dictionary: {file_path}")

            total_tdigest_dict = {k: merge_digest(k, v, tdigest_dict) for k, v in total_tdigest_dict.items()}
            sample_log_info[cancer].append((sample, "success", ""))
            success_count += 1
        except Exception as e:
            sample_log_info[cancer].append((sample, "failed", str(e)))
            fail_count += 1
            write_merge_log(sample_log_info, success_count, fail_count, len(digest_file_list))
            raise RuntimeError(f"Failed to merge {file_path}; see {LOG_FILE}: {e}") from e

    os.makedirs(SAVE_DIR, exist_ok=True)

    with open(os.path.join(SAVE_DIR, "total_gene_tdigest_dict.pickle"), "wb") as fp:
        pickle.dump(total_tdigest_dict, fp)

    total_median_dict = {k: v.quantile(0.5) for k, v in total_tdigest_dict.items()}
    with open(os.path.join(SAVE_DIR, "total_gene_median_dict.pickle"), "wb") as fp:
        pickle.dump(total_median_dict, fp)

    detected_median_dict = {k: v for k, v in total_median_dict.items() if not math.isnan(v)}
    with open(os.path.join(SAVE_DIR, "detected_gene_median_dict.pickle"), "wb") as fp:
        pickle.dump(detected_median_dict, fp)

    write_merge_log(sample_log_info, success_count, fail_count, len(digest_file_list))
    print(f"Median resources saved to: {SAVE_DIR}")
    print(f"Merging completed. Log saved to: {LOG_FILE}")


if __name__ == "__main__":
    main()