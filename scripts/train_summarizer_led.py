"""
Optional long-document legal summariser fine-tuning script using
`nsi319/legal-led-base-16384` (16k-token Longformer Encoder-Decoder) on `IN-Abs`.

Usage (Colab / Kaggle T4 GPU):
    pip install rouge-score
    python scripts/train_summarizer_led.py --train-file data/processed/inabs_train.jsonl --epochs 2
"""
import argparse
import json
import os
from typing import Dict, List


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="data/processed/inabs_train.jsonl")
    parser.add_argument("--backbone", default="nsi319/legal-led-base-16384")
    parser.add_argument("--out-dir", default="models/legal_led_inabs")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-input", type=int, default=4096)
    parser.add_argument("--max-target", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=500)
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    rows = load_jsonl(args.train_file)[: args.max_samples]
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSeq2SeqLM.from_pretrained(args.backbone).to(device)

    class InAbsDataset(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            it = self.items[idx]
            enc = tokenizer(
                it["document"], truncation=True, padding="max_length", max_length=args.max_input, return_tensors="pt"
            )
            tgt = tokenizer(
                it["summary"], truncation=True, padding="max_length", max_length=args.max_target, return_tensors="pt"
            )
            labels = tgt["input_ids"].squeeze(0)
            labels[labels == tokenizer.pad_token_id] = -100
            global_mask = torch.zeros_like(enc["attention_mask"].squeeze(0))
            global_mask[0] = 1
            return {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "global_attention_mask": global_mask,
                "labels": labels,
            }

    loader = DataLoader(InAbsDataset(rows), batch_size=1, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in loader:
            opt.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.item())
        print(f"Epoch {ep}/{args.epochs} | mean_loss={total/max(1,len(loader)):.4f}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print(f"Saved Legal-LED summariser weights -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
