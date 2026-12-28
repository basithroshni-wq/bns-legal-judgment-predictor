"""
Fine-tunes `law-ai/InLegalBERT` (or `law-ai/InCaseLawBERT`) on multi-label
Indian Legal Statute Identification (IL-TUR / ILSI JSONL produced by download_open_datasets.py).

Saves trained weights + label map to `models/inlegalbert_charges/`, which
`LegalJudgementPredictorPipeline` auto-loads via `NeuralChargeHead`.

Usage (Colab / Kaggle T4 GPU):
    python scripts/train_inlegalbert_charges.py --backbone law-ai/InLegalBERT --epochs 3
"""
import argparse
import json
import os
from collections import Counter
from typing import Dict, List


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="data/processed/ilsi_train.jsonl")
    parser.add_argument("--val-file", default="data/processed/ilsi_dev.jsonl")
    parser.add_argument("--backbone", default="law-ai/InLegalBERT")
    parser.add_argument("--out-dir", default="models/inlegalbert_charges")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--max-labels", type=int, default=50)
    args = parser.parse_args()

    import numpy as np
    import torch
    from sklearn.metrics import f1_score
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    train_rows = load_jsonl(args.train_file)
    val_path = args.val_file if os.path.exists(args.val_file) else args.train_file.replace("train", "validation")
    if os.path.exists(val_path):
        val_rows = load_jsonl(val_path)
    else:
        split_idx = int(0.85 * len(train_rows))
        val_rows = train_rows[split_idx:]
        train_rows = train_rows[:split_idx]

    # Build top-K label vocabulary
    lbl_counts: Counter = Counter()
    for r in train_rows:
        lbls = r["labels"] if isinstance(r["labels"], list) else [r["labels"]]
        for lbl in lbls:
            lbl_counts[str(lbl)] += 1
    top_labels = [lbl for lbl, _ in lbl_counts.most_common(args.max_labels)]
    label2id = {lbl: i for i, lbl in enumerate(top_labels)}
    print(f"Train={len(train_rows)}, Val={len(val_rows)}, NumLabels={len(top_labels)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)

    class StatuteDataset(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            r = self.rows[idx]
            enc = tokenizer(
                r["text"][:3000],
                truncation=True,
                padding="max_length",
                max_length=args.max_len,
                return_tensors="pt",
            )
            y = torch.zeros(len(top_labels), dtype=torch.float32)
            lbls = r["labels"] if isinstance(r["labels"], list) else [r["labels"]]
            for lbl in lbls:
                if str(lbl) in label2id:
                    y[label2id[str(lbl)]] = 1.0
            return {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": y,
            }

    train_loader = DataLoader(StatuteDataset(train_rows), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(StatuteDataset(val_rows), batch_size=args.batch_size)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(
        args.backbone,
        num_labels=len(top_labels),
        problem_type="multi_label_classification",
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_micro = -1.0
    os.makedirs(args.out_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                out = model(input_ids=input_ids, attention_mask=mask, labels=labels)
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())

        model.eval()
        all_preds, all_gold = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                probs = torch.sigmoid(logits).cpu().numpy()
                all_preds.append((probs >= 0.40).astype(int))
                all_gold.append(batch["labels"].numpy().astype(int))

        preds = np.vstack(all_preds)
        gold = np.vstack(all_gold)
        micro = float(f1_score(gold, preds, average="micro", zero_division=0))
        macro = float(f1_score(gold, preds, average="macro", zero_division=0))
        print(f"Epoch {epoch}/{args.epochs} | loss={total_loss/max(1,len(train_loader)):.4f} | micro-F1={micro:.4f} | macro-F1={macro:.4f}", flush=True)

        if micro >= best_micro:
            best_micro = micro
            model.save_pretrained(args.out_dir)
            tokenizer.save_pretrained(args.out_dir)
            with open(os.path.join(args.out_dir, "labels.json"), "w", encoding="utf-8") as f:
                json.dump(top_labels, f, indent=2)
            with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump({"backbone": args.backbone, "best_micro_f1": micro, "macro_f1": macro, "epochs": epoch}, f, indent=2)

    print(f"Saved best InLegalBERT weights (micro-F1={best_micro:.4f}) -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
