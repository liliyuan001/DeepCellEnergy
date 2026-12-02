# Purpose:
# Launch distributed DeepCellEnergy pretraining with torchrun.
#
# Workflow:
# 1. Set repository and workspace paths and configure visible CUDA devices.
# 2. Prepare offline W&B logging and launch one training worker per selected GPU.
#
# Inputs:
# - The token dictionary and package-relative gene mapping/EMPK resources.
# - WORK_ROOT/model_input/hf_data, including sorted_length.pickle.
#
# Outputs:
# - Training checkpoints, final weights, and logs under WORK_ROOT/pretraining.
#
# Usage:
# - Set REPO_ROOT and WORK_ROOT to absolute paths, then run this file with Bash.
# - Keep --nproc_per_node equal to the number of listed CUDA_VISIBLE_DEVICES.
# - Adjust the run name and training options for the intended training run.

REPO_ROOT="Your_Path/DeepCellEnergy"
MODEL_ROOT="${REPO_ROOT}/DeepCellEnergy_model"
PRIOR_ROOT="${MODEL_ROOT}/prior_knowledge"
WORK_ROOT="Your_Path/DeepCellEnergy_work"
cd "${MODEL_ROOT}" || exit 1

export CUDA_LAUNCH_BLOCKING=0
export TORCH_USE_CUDA_DSA=0
export PYTHONPATH="${MODEL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:512"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 #GPU Number
export WANDB_MODE="offline"

export WANDB_DIR="${WORK_ROOT}/pretraining/wandb_logs"
mkdir -p "$WANDB_DIR"


torchrun \
--nproc_per_node=7 \
--nnodes=1 \
--node_rank=0 \
--master_port=12348 \
"${MODEL_ROOT}/pretraining/DeepCellEnergy_module_pretrain.py" \
--run_name="model_name" \
--seed_num=0 \
--seed_val=42 \
--token_dict_path="${PRIOR_ROOT}/Dictionary/dict_pickle/gene_token_dict.pickle" \
--dataset_directory="${WORK_ROOT}/model_input/hf_data" \
--use_energy \
--aux_loss_weight=1000 \
--num_train_epochs=3 \
--train_micro_batch_size_per_gpu=12 \
--gradient_accumulation_steps=3 \
--max_learning_rate=2e-4 \
--warmup_steps=5000 \
--emb_warmup_steps=5000 \
--lr_scheduler_type="linear" \
--weight_decay=0.01 \
--dataloader_num_workers=8 \
--output_directory="${WORK_ROOT}/pretraining" \
--do_train \
--save_model \
--save_strategy="steps" \
--save_steps=5000 \
--gradient_checkpointing \
--fp16