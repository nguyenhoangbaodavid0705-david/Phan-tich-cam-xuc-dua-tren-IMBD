import argparse
import os
import random
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.dataset import prepare_splits, IMDbTransformerDataset
from src.models.transformer import TransformerSentimentModel
from src.engine import train_one_epoch, evaluate_model


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["project"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Chia dữ liệu train / val / test nếu chưa có
    train_file = os.path.join(cfg["data"]["processed_dir"], "train.csv")
    val_file = os.path.join(cfg["data"]["processed_dir"], "val.csv")

    if not (os.path.exists(train_file) and os.path.exists(val_file)):
        print("Splitting dataset into train/val/test...")
        prepare_splits(
            raw_path=cfg["data"]["raw_path"],
            processed_dir=cfg["data"]["processed_dir"],
            val_size=cfg["data"]["val_size"],
            test_size=cfg["data"]["test_size"],
            seed=cfg["project"]["seed"],
        )

    train_df = pd.read_csv(train_file)
    val_df = pd.read_csv(val_file)

    # 2. Khởi tạo Tokenizer & DataLoader
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["pretrained_name"])
    train_ds = IMDbTransformerDataset(train_df["review"], train_df["label"], tokenizer, cfg["model"]["max_len"])
    val_ds = IMDbTransformerDataset(val_df["review"], val_df["label"], tokenizer, cfg["model"]["max_len"])

    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False)

    # 3. Khởi tạo Model, Optimizer, Loss
    model = TransformerSentimentModel(
        model_name=cfg["model"]["pretrained_name"],
        num_classes=cfg["model"]["num_classes"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss()

    # 4. Vòng lặp huấn luyện chính
    os.makedirs(cfg["training"]["checkpoint_dir"], exist_ok=True)
    best_f1 = 0.0

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, is_transformer=True)
        val_loss, val_acc, val_f1 = evaluate_model(model, val_loader, criterion, device, is_transformer=True)

        print(
            f"Epoch {epoch}/{cfg['training']['epochs']} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            save_path = os.path.join(cfg["training"]["checkpoint_dir"], "best_model.pt")
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved best model to {save_path} (F1={best_f1:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)