#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Purpose:
Construct 768-dimensional gene energy metabolic prior knowledge (EMPK) vectors.

Workflow:
1. Collect pathway gene pairs and count each gene's occurrences within each pathway.
2. Train Word2Vec base vectors and add occurrence-weighted biases to the nine pathway segments.
3. Zero the final three dimensions, apply L2 normalization, and save the resources.

Inputs:
- Nine header-free gene-pair text files in GENESET_DIR; each line contains two gene symbols.

Outputs:
- metabolic_energy_knowledge_768_complete.pickle and pathway_metadata_complete.pickle in
  OUTPUT_DATA_DIR.
- A timestamped generation_report_*.txt in OUTPUT_LOG_DIR.

Usage:
- Set REPO_ROOT and WORK_ROOT; keep METABOLIC_FILES in its defined pathway order.
- New resources are written to WORK_ROOT/EMPK_construction/data.
- Random biases and multithreaded Word2Vec can vary between runs; use the supplied EMPK resource
  with the published model.
"""

import os
import pickle
import numpy as np
from collections import Counter
from datetime import datetime
from gensim.models import Word2Vec
from pathlib import Path

# ---------- User configuration ----------
REPO_ROOT = Path("Your_Path/DeepCellEnergy")
MODEL_ROOT = REPO_ROOT / "DeepCellEnergy_model"
PRIOR_ROOT = MODEL_ROOT / "prior_knowledge"
WORK_ROOT = Path("Your_Path/DeepCellEnergy_work")

GENESET_DIR = PRIOR_ROOT / "pathway_gene_sets/gene_pairs"
OUTPUT_DATA_DIR = WORK_ROOT / "EMPK_construction/data"
OUTPUT_LOG_DIR = WORK_ROOT / "EMPK_construction/logs"

# Keep this order consistent with the pathway segments used by the model.
METABOLIC_FILES = [
    "1_Glycolysis.txt", "2_Gluconeogenesis.txt", "3_TCA cycle.txt",
    "4_OXPHOS.txt", "5_Aerobic glycolysis.txt", "6_PPP.txt",
    "7_Pyruvate metabolism.txt", "8_Lipid metabolism.txt", "9_Glutamate and glutamine metabolism.txt"
]


def generate_advanced_metabolic_embedding():
    os.makedirs(OUTPUT_DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_LOG_DIR, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_content = ["=== EMPK Embedding Generation Log ===", f"Time: {datetime.now()}", "-"*50]

    # 1. Collect the gene-pair corpus and count gene occurrences per pathway.
    print("Collecting gene pairs and pathway-specific occurrence counts...")
    all_pairs = []
    gene_pathway_degree = {}  
    all_symbols = set()
    pathway_stats = {}

    for idx, filename in enumerate(METABOLIC_FILES):
        file_path = os.path.join(GENESET_DIR, filename)
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"Required pathway gene-pair file not found: {file_path}")

        current_pathway_genes = set()
        pair_count = 0
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                genes = line.strip().split()
                if len(genes) < 2: continue
                all_pairs.append(genes)
                pair_count += 1
                for g in genes:
                    all_symbols.add(g)
                    current_pathway_genes.add(g)
                    if g not in gene_pathway_degree:
                        gene_pathway_degree[g] = Counter()
                    gene_pathway_degree[g][idx] += 1

        pathway_name = filename.split('_', 1)[-1].replace('.txt', '')
        pathway_stats[idx] = {"name": pathway_name, "pairs": pair_count, "genes": len(current_pathway_genes)}

    if not all_pairs:
        raise ValueError("No valid gene pairs were found in the input files.")

    # 2. Train the Word2Vec base embeddings using the original parameters.
    print("Training Word2Vec base embeddings...")
    w2v_model = Word2Vec(sentences=all_pairs, vector_size=768, window=1, min_count=1, sg=1, epochs=30, workers=4)

    # 3. Allocate nine 85-dimensional segments; reserve the last three dimensions.
    hidden_size = 768
    num_pathways = 9
    segment_len = 85
    valid_dim_end = 765

    # 4. Add pathway-specific segment biases and normalize each gene vector.
    print("Constructing EMPK vectors with pathway-specific segment biases...")
    final_dict = {}

    for symbol in all_symbols:
        # A. Start from the Word2Vec base embedding.
        vec = w2v_model.wv[symbol].copy() if symbol in w2v_model.wv else np.random.normal(0, 0.01, hidden_size).astype(np.float32)

        # B. Bias the segments associated with this gene.
        for path_idx, count in gene_pathway_degree[symbol].items():
            weight = 1.0 + np.log1p(count)
            start = path_idx * segment_len
            end = start + segment_len
            bias_signal = np.random.normal(loc=weight, scale=0.05, size=segment_len)
            vec[start:end] += bias_signal.astype(np.float32)

        # C. Zero the final three dimensions and apply L2 normalization.
        vec[valid_dim_end:] = 0.0
        norm = np.linalg.norm(vec)
        if norm > 0: vec = vec / norm
        final_dict[symbol] = vec

    # ================= 5. Generation summary =================
    log_content.append("\n[Section 1: Pathway Summary]")
    for idx, stats in pathway_stats.items():
        log_content.append(f"Index {idx} | {stats['name']:<25} | Pairs: {stats['pairs']:<6} | Unique Genes: {stats['genes']}")

    log_content.append("\n[Section 2: Top Genes by Pair Incidence Count and Weight]")
    for idx, stats in pathway_stats.items():
        pathway_genes = [g for g in all_symbols if idx in gene_pathway_degree[g]]
        top_genes = sorted(pathway_genes, key=lambda x: gene_pathway_degree[x][idx], reverse=True)[:3]
        log_content.append(f"Pathway {stats['name']}:")
        for tg in top_genes:
            deg = gene_pathway_degree[tg][idx]
            w = 1.0 + np.log1p(deg)
            log_content.append(f"  - {tg:<10} | Pair Incidence Count: {deg:<4} | Calculated Weight: {w:.4f}")

    log_content.append("\n[Section 3: Pathway Segment Summary]")
    sample_gene = sorted(all_symbols, key=lambda x: len(gene_pathway_degree[x]), reverse=True)[0]
    sample_vec = final_dict[sample_gene]
    log_content.append(f"Sample Gene: {sample_gene} (Pathway indices: {list(gene_pathway_degree[sample_gene].keys())})")
    for i in range(num_pathways):
        seg_mean = np.mean(np.abs(sample_vec[i*segment_len : (i+1)*segment_len]))
        status = "in pathway" if i in gene_pathway_degree[sample_gene] else "background"
        log_content.append(f"  - Segment {i} ({pathway_stats[i]['name'][:10]}...): Mean Magnitude = {seg_mean:.6f} [{status}]")

    # 6. Save the symbol-to-EMPK dictionary.
    print("Saving EMPK resources...")
    data_path = os.path.join(OUTPUT_DATA_DIR, 'metabolic_energy_knowledge_768_complete.pickle')
    with open(data_path, 'wb') as f:
        pickle.dump(final_dict, f)

    pathway_meta = {
        'names': [pathway_stats[i]['name'] for i in range(num_pathways)],
        'segment_len': segment_len,
        'intervals': {pathway_stats[i]['name']: (i*segment_len, (i+1)*segment_len) for i in range(num_pathways)}
    }
    with open(os.path.join(OUTPUT_DATA_DIR, 'pathway_metadata_complete.pickle'), 'wb') as f:
        pickle.dump(pathway_meta, f)

    log_path = os.path.join(OUTPUT_LOG_DIR, f"generation_report_{timestamp}.txt")
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(log_content))

    print("\nEMPK construction completed.")
    print(f"Embedding file: {data_path}")
    print(f"Generation report: {log_path}")


if __name__ == "__main__":
    generate_advanced_metabolic_embedding()