import argparse
import os
import yaml
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.dataset import IMDbTransformerDataset
from src.models.transformer import TransformerSentimentModel
from src.metrics import compute_classification_metrics


def main(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_df = pd.read_csv(os.path.join(cfg["data"]["processed_dir"], "test.csv"))

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["pretrained_name"])
    test_ds = IMDbTransformerDataset(test_df["review"], test_df["label"], tokenizer, cfg["model"]["max_len"])
    test_loader = DataLoader(test_ds, batch_size=cfg["training"]["batch_size"], shuffle=False)

    model = TransformerSentimentModel(
        model_name=cfg["model"]["pretrained_name"],
        num_classes=cfg["model"]["num_classes"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    ckpt_path = os.path.join(cfg["training"]["checkpoint_dir"], "best_model.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(batch["label"].numpy().tolist())

    results = compute_classification_metrics(all_labels, all_preds)
    print("=== TEST SET EVALUATION ===")
    print(f"Accuracy : {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall   : {results['recall']:.4f}")
    print(f"F1-Score : {results['f1_score']:.4f}")
    print("\nClassification Report:\n", results["report"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)