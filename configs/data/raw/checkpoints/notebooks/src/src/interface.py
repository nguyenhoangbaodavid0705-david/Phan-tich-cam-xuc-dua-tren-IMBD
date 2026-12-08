import yaml
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.dataset import clean_text
from src.models.transformer import TransformerSentimentModel


class SentimentPredictor:
    def __init__(self, config_path: str = "configs/config.yaml", ckpt_path: str = "checkpoints/best_model.pt"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg["model"]["pretrained_name"])
        self.model = TransformerSentimentModel(
            model_name=self.cfg["model"]["pretrained_name"],
            num_classes=self.cfg["model"]["num_classes"],
            dropout=self.cfg["model"]["dropout"],
        ).to(self.device)
        self.model.load_state_dict(torch.load(ckpt_path, map_location=self.device))
        self.model.eval()

    @torch.no_grad()
    def predict(self, text: str):
        cleaned = clean_text(text)
        enc = self.tokenizer(
            cleaned,
            truncation=True,
            padding="max_length",
            max_length=self.cfg["model"]["max_len"],
            return_tensors="pt",
        )
        outputs = self.model(
            input_ids=enc["input_ids"].to(self.device),
            attention_mask=enc["attention_mask"].to(self.device),
        )
        probs = F.softmax(outputs.logits, dim=-1).squeeze(0).cpu().tolist()
        pred_idx = int(probs[1] >= probs[0])
        return {
            "sentiment": "Positive" if pred_idx == 1 else "Negative",
            "confidence": round(probs[pred_idx] * 100, 2),
            "probabilities": {"Negative": round(probs[0], 4), "Positive": round(probs[1], 4)},
        }


if __name__ == "__main__":
    predictor = SentimentPredictor()
    sample = "An absolute masterpiece! The cinematography and acting kept me hooked until the final frame."
    print(predictor.predict(sample))