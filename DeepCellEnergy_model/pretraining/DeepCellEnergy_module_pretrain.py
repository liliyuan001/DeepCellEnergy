#!/usr/bin/env python
# coding: utf-8
"""
Purpose:
Pretrain DeepCellEnergy with masked gene-token/expression prediction and EMPK knowledge fitting.

Workflow:
1. Read distributed-process settings, the token dictionary, and token-aligned EMPK resources.
2. Initialize the model and training arguments, then load the training Dataset and sequence lengths.
3. Run DeepCellEnergyPretrainer and save the final model when --save_model is enabled.

Inputs:
- --token_dict_path: the gene token dictionary paired with the training resources.
- --dataset_directory: a Hugging Face Dataset directory containing sorted_length.pickle.
- Gene mapping and EMPK resources from the model package's prior_knowledge directory.

Outputs:
- Checkpoints under <output_directory>/models/<run_name> and the final model in its models
  subdirectory.
- Trainer logs under <output_directory>/runs/<run_name>; W&B files use WANDB_DIR from the launcher.

Usage:
- Configure absolute paths and training options in run_pretrain.sh, then launch it with Bash.
- The launcher sets the package search path and passes --output_directory under
  WORK_ROOT/pretraining.
- Use --resume_from_checkpoint to select an existing training checkpoint when resuming.
"""

import os
os.environ["NCCL_DEBUG"] = "INFO"
#os.environ["OMPI_MCA_opal_cuda_support"] = "true"
os.environ["CONDA_OVERRIDE_GLIBC"] = "2.56"
os.environ["WANDB_MODE"]="offline"

import pickle
import random
import datetime
import numpy as np
import pytz
import argparse
import torch
import torch.utils.checkpoint 


original_checkpoint = torch.utils.checkpoint.checkpoint

def checkpoint_wrapper(*args, **kwargs):
    kwargs['use_reentrant'] = False
    return original_checkpoint(*args, **kwargs)

torch.utils.checkpoint.checkpoint = checkpoint_wrapper

import torch.distributed as dist
from transformers import BertConfig, TrainingArguments
from datasets import load_from_disk, disable_caching
disable_caching()
from DeepCellEnergy import DeepCellEnergyPretrainer, BertForMaskedLM
from DeepCellEnergy.utils import load_prior_embedding

def main(args):

    random.seed(args.seed_num)
    np.random.seed(args.seed_num)
    torch.manual_seed(args.seed_val)
    torch.cuda.manual_seed_all(args.seed_val)

    n_gpu = torch.cuda.device_count()
    args.local_rank = int(os.environ.get("LOCAL_RANK", -1))
    args.world_rank = int(os.environ.get("RANK", 0))
    args.world_size = int(os.environ.get("WORLD_SIZE", 1))


    training_output_dir = f"{args.output_directory}/models/{args.run_name}/"
    logging_dir = f"{args.output_directory}/runs/{args.run_name}/"
    model_output_dir = os.path.join(training_output_dir, "models/")


    model_output_file = os.path.join(model_output_dir, "pytorch_model.bin")
    if os.path.isfile(model_output_file) is True:
        raise Exception("Model already saved to this directory.")


    if args.world_rank == 0:
        os.makedirs(training_output_dir, exist_ok=True)
        os.makedirs(model_output_dir, exist_ok=True)

    print(f"Loading token dictionary from {args.token_dict_path}...")
    with open(args.token_dict_path, "rb") as fp:
        token_dictionary = pickle.load(fp)


    knowledges = dict()
    
    print("Loading Metabolic Prior Embedding...")

    energy_tensor = load_prior_embedding(token_dictionary_or_path=args.token_dict_path)
    knowledges['energy_knowledge'] = energy_tensor
    

    config = {
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "initializer_range": 0.02,
        "layer_norm_eps": 1e-12,
        "attention_probs_dropout_prob": 0.02,
        "hidden_dropout_prob": 0.02,
        "intermediate_size": 3072,
        "hidden_act": "gelu",
        "max_position_embeddings": 2048,
        "model_type": "bert",
        "num_attention_heads": 12,
        "pad_token_id": token_dictionary.get("<pad>"),
        "vocab_size": len(token_dictionary),
        "use_values": True,
        "use_cls_token": True,
        "use_energy": args.use_energy,          
        "aux_loss_weight":args.aux_loss_weight, 
        "warmup_steps": args.warmup_steps,
        "emb_warmup_steps": args.emb_warmup_steps,
    }

    print(f"Model Config: use_energy={config['use_energy']}, aux_loss_weight={config['aux_loss_weight']}")

    model_config = BertConfig(**config)
    
    model = BertForMaskedLM(model_config, knowledges=knowledges)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable() 

    model = model.train()


    training_args = {
        "run_name": args.run_name,
        "fp16": args.fp16,
        "fp16_opt_level": "O1",
        "ddp_find_unused_parameters": False,
        "gradient_checkpointing": args.gradient_checkpointing,
        "dataloader_num_workers": args.dataloader_num_workers,
        "learning_rate": args.max_learning_rate,
        "do_train": args.do_train,
        "do_eval": args.do_eval,
        "group_by_length": True,
        "length_column_name": "length",
        "disable_tqdm": False,
        "lr_scheduler_type": args.lr_scheduler_type,
        "warmup_steps": args.warmup_steps,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "weight_decay": args.weight_decay,
        "per_device_train_batch_size": args.train_micro_batch_size_per_gpu,
        "num_train_epochs": args.num_train_epochs, 
        "save_strategy": "steps" if args.save_model else "no",
        "save_steps": args.save_steps if args.save_model else 0,
        "logging_steps": 100, 
        "output_dir": training_output_dir,
        "logging_dir": logging_dir,
        "report_to": "wandb", 
    }
    training_args = TrainingArguments(**training_args)

    print(f"Loading dataset from {args.dataset_directory}...")
    train_dataset = load_from_disk(args.dataset_directory)
    example_lengths_file = os.path.join(args.dataset_directory, 'sorted_length.pickle')

    if args.world_rank == 0:
        print("Starting training.")

    trainer = DeepCellEnergyPretrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        example_lengths_file=example_lengths_file,
        token_dictionary=token_dictionary,
    )

    if args.resume_from_checkpoint is not None:
        print(f"Resuming training from checkpoint: {args.resume_from_checkpoint}")
    
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    
    if args.save_model:
        trainer.save_model(model_output_dir)

    if args.world_rank == 0:
        print("\n" + "="*50)
        print(f"Pretraining Finished Successfully! ")
        print(f"Model saved at: {model_output_dir}")
        print("="*50 + "\n")
    if dist.is_initialized():
        dist.destroy_process_group()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", default="energy_pretrain_v1", type=str,)
    parser.add_argument('--seed_num', type=int, default=0,)
    parser.add_argument('--seed_val', type=int, default=42,)
    parser.add_argument("--token_dict_path", default=None, type=str, required=True,)
    parser.add_argument("--dataset_directory", default=None, type=str, required=True,)
    parser.add_argument("--num_train_epochs", default=5, type=int,)
    parser.add_argument("--train_micro_batch_size_per_gpu", default=8, type=int,)
    parser.add_argument("--eval_micro_batch_size_per_gpu", default=8, type=int,)
    parser.add_argument("--max_learning_rate", default=5e-5, type=float,)
    parser.add_argument("--min_learning_rate", default=0.0, type=float,)
    parser.add_argument("--warmup_steps", default=1000, type=int,)
    parser.add_argument("--emb_warmup_steps", default=1000, type=int,)
    parser.add_argument("--lr_scheduler_type", default="linear", type=str,)
    parser.add_argument("--weight_decay", default=0.01, type=float,)
    parser.add_argument("--dataloader_num_workers", default=4, type=int,)
    parser.add_argument("--output_directory", default="./output", type=str, required=True,)
    parser.add_argument("--do_train", action="store_true",)
    parser.add_argument("--do_eval", action="store_true",)
    parser.add_argument("--save_model", action="store_true",)
    parser.add_argument("--save_strategy", default="steps", type=str, help="The checkpoint save strategy to use.")
    parser.add_argument("--save_steps", default=5000, type=int,)
    parser.add_argument("--local-rank", type=int, default=-1,) 
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,)
    parser.add_argument("--fp16", action="store_true",)
    parser.add_argument("--gradient_checkpointing", default=False, action="store_true",)
    parser.add_argument("--use_energy", action="store_true", help="Whether to use metabolic energy constraint.")
    parser.add_argument("--aux_loss_weight", default=1000, type=float, help="Weight for the auxiliary metabolic loss.")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to a checkpoint folder to resume training from.")
    args = parser.parse_args()

    if not os.path.exists(args.token_dict_path):
        raise FileNotFoundError(f"Token dictionary not found at {args.token_dict_path}")

    main(args)