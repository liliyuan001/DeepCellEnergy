# DeepCellEnergy

DeepCellEnergy is a pretrained single-cell model developed to characterize cellular multi-energy metabolism (MEM) from single-cell transcriptomic data. It integrates gene expression with energy metabolic prior knowledge encoded as gene-level energy metabolic prior knowledge (EMPK) vectors.

DeepCellEnergy generates cell embeddings that are used to calculate relative activity scores for nine energy metabolic pathways. These scores jointly describe the MEM features of individual cells.

This repository provides:

- Data preprocessing, quality control, and model input construction.
- Gene-level EMPK vector construction.
- DeepCellEnergy pretraining and cell embedding extraction.
- MEM pathway score calculation.
- Pathway reference embedding and calibration parameter construction.

## Model Architecture

![DeepCellEnergy model architecture](docs/images/DeepCellEnergy_architecture.png)

## Energy Metabolic Pathways

DeepCellEnergy calculates scores for the following nine pathways:

1. Glycolysis
2. Gluconeogenesis
3. TCA cycle
4. OXPHOS
5. Aerobic glycolysis
6. PPP
7. Pyruvate metabolism
8. Lipid metabolism
9. Glutamate and glutamine metabolism

OXPHOS denotes oxidative phosphorylation, and PPP denotes the pentose phosphate pathway.

The output scores represent transcriptome-based relative pathway activities and their combinations.

## scMEM Platform

To explore the cancer-specific results generated using DeepCellEnergy, visit the interactive [scMEM platform](https://bio-bigdata.hrbmu.edu.cn/scMEM/home). scMEM covers 43 cancer types and provides cellular MEM features, MEM reprogramming trajectories, and related CNV, regulatory network, prognostic, and candidate drug analyses.

## Repository Structure

```text
DeepCellEnergy/
├── README.md
├── LICENSE
├── requirements.txt
├── docs/
│   └── images/
│       └── DeepCellEnergy_architecture.png
├── DeepCellEnergy_model_data/
│   ├── 1_map_gene_symbols_to_ensembl.py
│   ├── 2_quality_control.py
│   ├── 3_calculate_nonzero_gene_medians.py
│   ├── 4_merge_qc_datasets.py
│   └── 5_normalize_and_build_model_inputs.py
└── DeepCellEnergy_model/
    ├── DeepCellEnergy/
    │   ├── __init__.py
    │   ├── modeling_bert.py
    │   ├── knowledge_embeddings.py
    │   ├── pretrainer.py
    │   ├── data_collator.py
    │   ├── output.py
    │   └── utils.py
    ├── pretraining/
    │   ├── DeepCellEnergy_module_pretrain.py
    │   └── run_pretrain.sh
    ├── inference_code/
    │   ├── 1_inference_cell_embeddings.py
    │   └── 2_calculate_mem_scores.py
    ├── reference_construction/
    │   ├── 1_calculate_initial_pathway_scores.py
    │   ├── 2_select_reference_cells.py
    │   ├── 3_build_pathway_reference_embeddings.py
    │   ├── 4_calculate_subspace_cosine_similarity.py
    │   └── 5_build_calibration_parameters.py
    ├── prior_knowledge/
    │   ├── construction/
    │   │   └── build_empk_vectors.py
    │   ├── Dictionary/
    │   ├── Energy_knowledge/
    │   ├── MEM_reference/
    │   └── pathway_gene_sets/
    │       └── gene_pairs/
    └── DeepCellEnergy_pretrained_model/
        └── Downloaded pretrained model files
```

`DeepCellEnergy_model_data/` contains data preparation scripts. Input single-cell datasets and generated results are stored in a separate user-defined working directory.

## Installation

### Reference Environment

The provided requirements target Linux x86_64 and Python 3.9.13.

| Component | Reference version |
|---|---|
| Python | 3.9.13 |
| PyTorch | 2.7.0+cu126 |
| Transformers | 4.30.0 |
| CUDA build used by PyTorch | 12.6 |
| cuDNN | 9.5.1 |

Cell embedding extraction and pathway reference embedding construction require a CUDA-enabled NVIDIA GPU. MEM scoring from existing embeddings uses CPU-based numerical operations.

### Install Dependencies

Clone the repository:

```bash
git clone https://github.com/liliyuan001/DeepCellEnergy.git
cd DeepCellEnergy
```

Create and activate a virtual environment using Python 3.9.13:

```bash
python3.9 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` includes the PyTorch CUDA 12.6 package source. Use an NVIDIA driver compatible with this build.

Check the installed PyTorch environment:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

## Pretrained Model and Resources

### Download the Pretrained Model

Download the DeepCellEnergy pretrained model from:

**[Google Drive: DeepCellEnergy pretrained model](https://drive.google.com/drive/folders/1nPSOvxXXcVaCdu6CfOMh1cZJiHU87cvp?usp=sharing)**

Place the downloaded files directly in:

```text
DeepCellEnergy_model/DeepCellEnergy_pretrained_model/
├── config.json
├── generation_config.json
├── pytorch_model.bin
└── training_args.bin
```

| File | Description |
|---|---|
| `config.json` | Model configuration |
| `pytorch_model.bin` | Pretrained model weights |
| `generation_config.json` | Saved generation configuration |
| `training_args.bin` | Arguments recorded from the original training run |

The configuration and weights are required for model loading. The current inference scripts do not read `training_args.bin`.

### Included Resources

| Resource | Repository location |
|---|---|
| Gene dictionaries, token vocabulary, and gene medians | `DeepCellEnergy_model/prior_knowledge/Dictionary/` |
| Gene-level EMPK vectors and pathway segment metadata | `DeepCellEnergy_model/prior_knowledge/Energy_knowledge/` |
| Pathway reference embeddings and calibration parameters | `DeepCellEnergy_model/prior_knowledge/MEM_reference/` |
| Nine pathway gene lists | `DeepCellEnergy_model/prior_knowledge/pathway_gene_sets/` |
| Pathway gene pairs used for EMPK construction | `DeepCellEnergy_model/prior_knowledge/pathway_gene_sets/gene_pairs/` |

Use the pretrained model together with its paired dictionaries, gene medians, EMPK vectors, pathway reference embeddings, and calibration parameters.

## Path Configuration

The scripts contain editable configuration blocks. Before running a workflow, replace the placeholder paths inside each participating script with actual absolute paths.

The main path definitions are:

```python
REPO_ROOT = Path("/absolute/path/to/DeepCellEnergy")
MODEL_ROOT = REPO_ROOT / "DeepCellEnergy_model"
PRIOR_ROOT = MODEL_ROOT / "prior_knowledge"
WORK_ROOT = Path("/absolute/path/to/DeepCellEnergy_work")
```

Reference construction scripts additionally use:

```python
REFERENCE_ROOT = WORK_ROOT / "reference_construction"
```

| Variable | Meaning |
|---|---|
| `REPO_ROOT` | Root of the cloned repository |
| `MODEL_ROOT` | Model implementation and resource directory |
| `PRIOR_ROOT` | Published dictionaries and prior/reference resources |
| `WORK_ROOT` | User input data, intermediate files, logs, and results |
| `REFERENCE_ROOT` | Outputs generated while constructing reference resources |

Some scripts only require `WORK_ROOT`. Keep the configured values consistent across scripts belonging to the same workflow.

These settings are defined within individual scripts. Edit the Python configuration blocks and the corresponding variables in `run_pretrain.sh`; setting shell environment variables alone does not update the Python path constants.

Use separate working directories for independent datasets or model variants. Several intermediate filenames, including `all_merged_data.h5ad` and `dataset_emb.pkl`, are fixed within each working directory.

All commands below are run from the repository root.

## Calculate MEM Features with the Published Model

### 1. Prepare Input Data

The preprocessing scripts use human single-cell count matrices in H5AD format.

Prepare the input directory as:

```text
WORK_ROOT/
└── input_h5ad/
    └── Organ/
        └── Cancer_type/
            ├── Sample_1_count.h5ad
            └── Sample_2_count.h5ad
```

Input requirements:

- `adata.X` contains unnormalized counts; sparse matrices are recommended.
- `adata.var_names` contains gene symbols before gene mapping.
- Cell identifiers are stored in `adata.obs_names`.
- Sample filenames end with `_count.h5ad`.

If the input already uses matching Ensembl gene IDs, start with quality control and set its `INPUT_ROOT` to the appropriate input directory.

### 2. Preprocess and Construct Model Inputs

Configure the paths, then run:

```bash
python DeepCellEnergy_model_data/1_map_gene_symbols_to_ensembl.py
python DeepCellEnergy_model_data/2_quality_control.py
python DeepCellEnergy_model_data/4_merge_qc_datasets.py
python DeepCellEnergy_model_data/5_normalize_and_build_model_inputs.py
```

For the published model, keep the provided gene median dictionary selected in the normalization script:

```python
median_dict_path = PRIOR_ROOT / "Dictionary/dict_gene_median/detected_gene_median_dict.pickle"
```

`3_calculate_nonzero_gene_medians.py` is used when constructing a new training corpus, as described in the pretraining section.

The main preprocessing outputs are:

```text
WORK_ROOT/
├── output_h5ad_ensembl/
├── pretraining_QC/
├── merged_data/
│   └── all_merged_data.h5ad
└── model_input/
    ├── h5ad_data/
    │   └── normalized_qc_data.h5ad
    ├── hf_data/
    │   ├── Hugging Face Dataset files
    │   └── sorted_length.pickle
    └── logs/
```

The generated Dataset contains aligned `input_ids`, `values`, `length`, `species`, and `cell_id` fields. `sorted_length.pickle` follows the same Dataset row order.

An existing QC-filtered count matrix with matching Ensembl IDs can also be assigned directly to `h5ad_path` in the model input construction script.

### 3. Extract Cell Embeddings

Configure `1_inference_cell_embeddings.py`:

```python
CHECKPOINT_PATH = MODEL_ROOT / "DeepCellEnergy_pretrained_model"
DATASET_PATH = WORK_ROOT / "model_input/hf_data"
ADATA_PATH = WORK_ROOT / "model_input/h5ad_data/normalized_qc_data.h5ad"
OUTPUT_PATH = WORK_ROOT / "cell_embeddings/dataset_emb.pkl"
```

Set `GPU_ID` to an available device index among the CUDA devices visible to PyTorch, then run:

```bash
python DeepCellEnergy_model/inference_code/1_inference_cell_embeddings.py
```

The script extracts the Transformer final-layer CLS representation for each matched cell.

The output pickle contains:

| Field | Content |
|---|---|
| `cell_ids` | Matched cell identifiers in H5AD order |
| `embeddings` | NumPy array with shape `(n_cells, 768)` |

### 4. Calculate MEM Pathway Scores

In `2_calculate_mem_scores.py`, set `DATASET_NAME` and retain the published reference resource paths:

```python
ANCHOR_PATH = PRIOR_ROOT / "MEM_reference/energy_pathway_emb.pickle"
CALIBRATION_PARAM_PATH = PRIOR_ROOT / "MEM_reference/calibration_params.pickle"
```

Run:

```bash
python DeepCellEnergy_model/inference_code/2_calculate_mem_scores.py
```

The script calculates cosine similarities in nine fixed pathway subspaces, applies the reference P1/P99 calibration, and clips the resulting scores to `[0, 1]`.

Outputs:

```text
WORK_ROOT/
└── MEM_scores/
    ├── csv/
    │   └── Your_Dataset_metabolic_scores.csv
    ├── h5ad/
    │   └── Your_Dataset_with_scores.h5ad
    └── log.txt
```

`Your_Dataset` is replaced by the configured `DATASET_NAME`.

The CSV contains the matched cell metadata and nine pathway score columns. The H5AD stores these scores in `adata.obs`.

## Pretrain a New Model

### 1. Prepare a Training Corpus

Run gene mapping and QC as described above. Calculate corpus-wide nonzero gene medians and merge the QC matrices:

```bash
python DeepCellEnergy_model_data/3_calculate_nonzero_gene_medians.py
python DeepCellEnergy_model_data/4_merge_qc_datasets.py
```

The new median resources are saved under:

```text
WORK_ROOT/pretraining_gene_medians/data/
```

In `5_normalize_and_build_model_inputs.py`, select the newly generated median dictionary:

```python
median_dict_path = WORK_ROOT / "pretraining_gene_medians/data/detected_gene_median_dict.pickle"
```

Then construct the training Dataset:

```bash
python DeepCellEnergy_model_data/5_normalize_and_build_model_inputs.py
```

Keep this median dictionary with the new model's resource set so that subsequent inference uses the same normalization reference.

### 2. Optionally Rebuild EMPK Resources

If you choose to rebuild EMPK resources, complete this step and configure the selected resources before launching pretraining. Otherwise, retain the supplied EMPK resources and proceed to the next step.

Run:

```bash
python DeepCellEnergy_model/prior_knowledge/construction/build_empk_vectors.py
```

New resources are written to:

```text
WORK_ROOT/EMPK_construction/data/
├── metabolic_energy_knowledge_768_complete.pickle
└── pathway_metadata_complete.pickle
```

For training with rebuilt EMPK resources, prepare a separate project copy and place the selected files in that copy's:

```text
DeepCellEnergy_model/prior_knowledge/Energy_knowledge/
```

Set the new workflow's `REPO_ROOT` to that project copy.

The training entry point obtains its gene mapping and EMPK resources through the imported model package. Changing `WORK_ROOT` alone does not select a rebuilt EMPK file.

Keep the new model, gene medians, token dictionary, gene mapping, and EMPK resources together as a matching resource set.

### 3. Configure and Launch Pretraining

Edit `DeepCellEnergy_model/pretraining/run_pretrain.sh`:

- Set `REPO_ROOT` and `WORK_ROOT`.
- Set `--run_name`.
- Configure `CUDA_VISIBLE_DEVICES` and `--nproc_per_node`.
- Adjust training options for the intended run.

The number of worker processes must match the number of selected GPUs. The supplied launcher selects seven GPUs; for one GPU, set:

```bash
export CUDA_VISIBLE_DEVICES=0
```

and:

```bash
--nproc_per_node=1
```

Launch pretraining:

```bash
bash DeepCellEnergy_model/pretraining/run_pretrain.sh
```

Outputs follow the existing training directory structure:

```text
WORK_ROOT/
└── pretraining/
    ├── models/
    │   └── RUN_NAME/
    │       ├── Training checkpoints
    │       └── models/
    │           └── Final saved model files
    ├── runs/
    │   └── RUN_NAME/
    └── wandb_logs/
```

W&B logging is configured in offline mode.

To use a newly trained model, set `CHECKPOINT_PATH` in cell inference and pathway reference construction to the appropriate saved model directory. For resuming the original training progress, pass a training checkpoint to `--resume_from_checkpoint`.

## Construct New MEM Reference Resources

Published-model inference uses the provided files in `prior_knowledge/MEM_reference/`. The following workflow constructs a new pathway reference embedding and calibration set.

Use a dedicated working directory for reference construction.

### 1. Prepare the Reference Dataset

Prepare model inputs for a fixed reference cell pool using the preprocessing workflow and the resources paired with the selected model.

Set `HF_DATA_PATH` in both:

- `1_calculate_initial_pathway_scores.py`
- `3_build_pathway_reference_embeddings.py`

to the same prepared Hugging Face Dataset.

The template location is:

```python
HF_DATA_PATH = WORK_ROOT / "reference_huggingface_dataset"
```

This variable can point directly to the actual Dataset output directory from preprocessing. Keep cell IDs and Dataset row order unchanged between initial scoring and pathway reference embedding construction.

### 2. Select Reference Cells and Build Reference Embeddings

Run:

```bash
python DeepCellEnergy_model/reference_construction/1_calculate_initial_pathway_scores.py
python DeepCellEnergy_model/reference_construction/2_select_reference_cells.py
python DeepCellEnergy_model/reference_construction/3_build_pathway_reference_embeddings.py
```

The default selection strategy retains up to 6000 high-scoring cells per pathway.

The scripts produce:

```text
WORK_ROOT/reference_construction/
├── initial_pathway_scores/
│   └── data/
│       └── all_cells_energy_scores.pickle
├── champion_cells/
│   └── data/
│       └── champion_cells_dict.pickle
└── pathway_reference_embeddings/
    └── data/
        └── energy_pathway_emb.pickle
```

Pathway reference construction retains pathway genes in the selected cells, extracts CLS representations, averages them per pathway, and L2-normalizes each mean.

The current template uses batch size 64 and dynamic padding without an explicit attention mask. Keep these construction settings consistent when generating comparable reference resources.

### 3. Calculate Raw Similarities for the Calibration Pool

Prepare complete-cell embeddings for the fixed calibration cell pool using `1_inference_cell_embeddings.py`.

Set its `DATASET_PATH` and `ADATA_PATH` to the calibration Dataset and its paired H5AD. Use the same pretrained model and resources as pathway reference construction.

In `4_calculate_subspace_cosine_similarity.py`, select:

- The newly generated `energy_pathway_emb.pickle`.
- The calibration pool's complete-cell embedding file.
- Its paired H5AD.
- A suitable `DATASET_NAME`.

Run:

```bash
python DeepCellEnergy_model/inference_code/1_inference_cell_embeddings.py
python DeepCellEnergy_model/reference_construction/4_calculate_subspace_cosine_similarity.py
```

Raw similarity CSVs are saved under:

```text
WORK_ROOT/reference_construction/raw_subspace_scores/csv_subspace/
```

For multiple calibration datasets, run the raw similarity script for each dataset with a distinct `DATASET_NAME` and matching input paths. Collect their CSVs under the directory selected by `CSV_ROOT`, using the same pathway reference embeddings throughout.

### 4. Build Calibration Parameters

Run:

```bash
python DeepCellEnergy_model/reference_construction/5_build_calibration_parameters.py
```

The script calculates pathway-specific P1/P99 bounds from all non-missing reference scores.

Outputs:

```text
WORK_ROOT/reference_construction/calibration/
├── calibration_params.pickle
└── plots_global_dist/
    └── global_score_distribution.png
```

Sampling affects only the distribution plot.

### 5. Use the New Reference Set

In `2_calculate_mem_scores.py`, select both new resources:

```python
ANCHOR_PATH = WORK_ROOT / "reference_construction/pathway_reference_embeddings/data/energy_pathway_emb.pickle"
CALIBRATION_PARAM_PATH = WORK_ROOT / "reference_construction/calibration/calibration_params.pickle"
```

Set `CELL_EMB_PATH` and `H5AD_PATH` to the dataset being analyzed, then run the MEM scoring script.

Use the pathway reference embeddings and calibration parameters as a matched pair with the model and normalization resources used to construct them.

## Support

Please report bugs and usage questions through [GitHub Issues](https://github.com/liliyuan001/DeepCellEnergy/issues).

## License

The repository code is licensed under the [MIT License](LICENSE).
