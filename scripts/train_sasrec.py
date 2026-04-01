#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os

# Add the parent directory to the path to find the source module
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

import random
import pandas as pd

import torch
import numpy as np
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (EarlyStopping, ModelCheckpoint, ModelSummary)

from pytorch_lightning.loggers import TensorBoardLogger
import matplotlib.pyplot as plt
from source.model import SASRec
from source.modules import SeqRec
from source.datasets import (CausalLMDataset, CausalLMPredictionDataset, PaddingCollateFn)
from source.preprocessing.preparation import get_last_item, remove_last_item
from source.postprocess import preds2recs
from source.metrics import Evaluator

def create_dataloader(dataset, cfg, collate_fn, shuffle=False):
    """Create a DataLoader for the given dataset."""
    return DataLoader(
        dataset,
        batch_size=cfg["batch_size"] if shuffle else cfg["test_batch_size"],
        shuffle=shuffle,
        num_workers=cfg["num_workers"],
        collate_fn=collate_fn,
    )

def setup_trainer(cfg, log_dir):
    """Initialize the PyTorch Lightning trainer and return checkpoint callback."""
    checkpoint_callback = ModelCheckpoint(
        dirpath=log_dir,
        save_top_k=1,
        monitor="train_loss",  # Changed from val_ndcg to train_loss since we're not using validation
        mode="min",  # Changed from max to min since we're monitoring loss
        save_weights_only=True,
        filename=(
            f"checkpoint_"
            f"{cfg['train']['filter_seen']}_"
            f"{cfg['random_state']}"
        )
    )
    
    callbacks = [
        ModelSummary(max_depth=4),
        checkpoint_callback,
    ]
    logger = TensorBoardLogger(save_dir=log_dir, name=".")
    
    trainer = pl.Trainer(
        max_epochs=cfg["train"]["max_epochs"],
        callbacks=callbacks,
        enable_checkpointing=True,
        logger=logger,
    )
    return trainer, checkpoint_callback

def get_model_size(model):
    """Calculates the size of the model in megabytes."""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    return size_all_mb

def main():
    # Используем директорию logs в проекте для сохранения модели
    model_save_path = os.path.join(parent_dir, "logs", "food_recommendations")
    
    config = {
        "dataset_name": "food_recommendations",
        "data_path": os.path.join(parent_dir, "processed_data"),  # Use absolute path
        "logg_path": model_save_path,  # Сохраняем логи в ту же директорию, где будет модель
        "time_col": "timestamp",

        "random_state": 42,

        "data": {
            "max_length": 128,
            "batch_size": 32,
            "test_batch_size": 32,
            "num_workers": 4  # Reduced from 8 to 4 based on warning
        },

        "model": {
            "maxlen": 128,
            "hidden_units": 64,
            "num_blocks": 2,
            "num_heads": 2,
            "dropout_rate": 0.1
        },

        "train": {
            "lr": 0.001,
            "max_epochs": 50,  # Set to 50 epochs as requested
            "patience": 10,
            "filter_seen": True
        }
    }

    # Set up random seeds
    pl.seed_everything(config["random_state"])
    torch.manual_seed(config["random_state"])
    random.seed(config["random_state"])
    np.random.seed(config["random_state"])

    # Load data
    dataset_name = config["dataset_name"]
    data_path = config["data_path"]
    
    print(f"Looking for data in: {data_path}")
    
    # Check if files exist
    full_data_path = os.path.join(data_path, f"full_{dataset_name}.csv")
    
    print(f"Full data path: {full_data_path}")
    print(f"File exists: {os.path.exists(full_data_path)}")
    
    # Load full data for training
    full_data = pd.read_csv(full_data_path)
    
    print(f"Full data shape: {full_data.shape}")
    
    # Initialize model
    model = SASRec(
        item_num=int(full_data.item_id.max()),
        **config["model"], 
    )

    seqrec_module = SeqRec(model, lr=config["train"]["lr"], predict_top_k=10, filter_seen=config["train"]["filter_seen"])
    
    # Create datasets and dataloaders
    train_set = CausalLMDataset(full_data, config["data"]["max_length"])
    train_loader = create_dataloader(train_set, config["data"], PaddingCollateFn(), shuffle=True)

    # Print model size
    size_all_mb = get_model_size(model)
    print(f"Model size: {size_all_mb:.3f} MB")

    # Setup log directory
    log_dir = os.path.join(
        config["logg_path"]
    )
    os.makedirs(log_dir, exist_ok=True)
    print(f"Logs will be saved to: {log_dir}")

    # Train the model
    trainer, checkpoint = setup_trainer(config, log_dir)
    trainer.fit(seqrec_module, train_loader)

    # Load best model
    best_model_path = checkpoint.best_model_path
    print(f"Best model saved at: {best_model_path}")
    
    # Копируем модель в нужный файл для работы с Telegram ботом
    target_path = os.path.join(model_save_path, "checkpoint_True_42.ckpt")
    import shutil
    try:
        # Если модель уже сохранена в нужном месте, но с другим именем, просто копируем её
        if os.path.dirname(best_model_path) == model_save_path:
            shutil.copy(best_model_path, target_path)
            print(f"Model copied to {target_path} for use with the Telegram bot")
        else:
            print(f"Model already saved at: {best_model_path}")
    except Exception as e:
        print(f"Could not copy model: {e}")

if __name__ == "__main__":
    main() 