"""
Fine-tunes `law-ai/InLegalBERT` (or `law-ai/InCaseLawBERT`) on multi-label
Indian Legal Statute Identification (IL-TUR/lsi or IN-Abs criminal JSONL).

Features:
  - Class-balanced `weighted_bce` (capped inverse-frequency pos_weight) or `focal` loss
  - Validation threshold tuning (micro-F1 grid search -> `threshold.json`)
  - Full thesis metrics: micro-F1, macro-F1, Precision@1/3/5, Hamming loss
  - Gradient clipping, cosine LR schedule with warmup, optional Google Drive save

Usage (Colab / Kaggle T4 GPU):
    python scripts/train_inlegalbert_charges.py --backbone law-ai/InLegalBERT --loss weighted_bce --epochs 3
"""
import argparse
import json
import os
import shutil
from collections import Counter
from typing import Dict, List


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def precision_at_k(probs, gold, k: int) -> float:
    import numpy as np

    topk = np.argsort(-probs, axis=1)[:, :k]
    hits = 0.0
    for i in range(probs.shape[0]):
        hits += float(gold[i, topk[i]].sum()) / float(k)
    return hits / max(1, probs.shape[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="data/processed/ilsi_train.jsonl")
    parser.add_argument("--val-file", default="data/processed/ilsi_dev.jsonl")
    parser.add_argument("--backbone", default="law-ai/InLegalBERT")
    parser.add_argument("--out-dir", default="models/inlegalbert_charges")
    parser.add_argument("--loss", choices=["bce", "weighted_bce", "focal"], default="weighted_bce")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=384)
    parser.add_argument("--max-labels", type=int, default=50)
    parser.add_argument("--save-drive", default="", help="Optional Google Drive dir to copy best checkpoint")
    args = parser.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import f1_score, hamming_loss
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    train_rows = load_jsonl(args.train_file)
    val_path = args.val_file if os.path.exists(args.val_file) else args.train_file.replace("train", "validation")
    if os.path.exists(val_path):
        val_rows = load_jsonl(val_path)
    else:
        split_idx = int(0.85 * len(train_rows))
        val_rows = train_rows[split_idx:]
        train_rows = train_rows[:split_idx]

    # Build top-K label vocabulary from training split
    lbl_counts: Counter = Counter()
    for r in train_rows:
        lbls = r["labels"] if isinstance(r["labels"], list) else [r["labels"]]
        for lbl in lbls:
            lbl_counts[str(lbl)] += 1
    top_labels = [lbl for lbl, _ in lbl_counts.most_common(args.max_labels)]
    label2id = {lbl: i for i, lbl in enumerate(top_labels)}
    print(f"Train={len(train_rows)}, Val={len(val_rows)}, NumLabels={len(top_labels)}, Loss={args.loss}", flush=True)

    # Capped inverse-frequency pos_weight for imbalanced multi-label statutes
    n_tr = max(1, len(train_rows))
    pos_counts = np.array([max(1, lbl_counts[lbl]) for lbl in top_labels], dtype=np.float32)
    raw_pw = (n_tr - pos_counts) / pos_counts
    pos_weight = np.clip(raw_pw, 1.0, 15.0)

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)

    class StatuteDataset(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            r = self.rows[idx]
            text = r["text"]
            if isinstance(text, list):
                text = " ".join(str(t) for t in text)
            enc = tokenizer(
                str(text)[:3000],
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
    pw_tensor = torch.tensor(pos_weight, dtype=torch.float32, device=device)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.backbone,
        num_labels=len(top_labels),
        problem_type="multi_label_classification",
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    def compute_loss(logits, labels):
        if args.loss == "weighted_bce":
            return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pw_tensor)
        if args.loss == "focal":
            bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
            pt = torch.exp(-bce)
            return (((1.0 - pt) ** 2.0) * bce).mean()
        return F.binary_cross_entropy_with_logits(logits, labels)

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
                logits = model(input_ids=input_ids, attention_mask=mask).logits
                loss = compute_loss(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item())

        model.eval()
        all_probs, all_gold = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                all_probs.append(torch.sigmoid(logits).cpu().numpy())
                all_gold.append(batch["labels"].numpy().astype(int))

        probs = np.vstack(all_probs)
        gold = np.vstack(all_gold)

        # Tune decision threshold on validation split
        best_thr, best_ep_micro = 0.40, -1.0
        for thr in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
            score = float(f1_score(gold, (probs >= thr).astype(int), average="micro", zero_division=0))
            if score > best_ep_micro:
                best_ep_micro = score
                best_thr = thr

        preds = (probs >= best_thr).astype(int)
        macro = float(f1_score(gold, preds, average="macro", zero_division=0))
        h_loss = float(hamming_loss(gold, preds))
        p1 = precision_at_k(probs, gold, 1)
        p3 = precision_at_k(probs, gold, 3)
        p5 = precision_at_k(probs, gold, 5)

        print(
            f"Epoch {epoch}/{args.epochs} | loss={total_loss/max(1,len(train_loader)):.4f} | "
            f"thr={best_thr:.2f} | micro-F1={best_ep_micro:.4f} | macro-F1={macro:.4f} | "
            f"P@1={p1:.3f} P@3={p3:.3f} P@5={p5:.3f} | hamming={h_loss:.4f}",
            flush=True,
        )

        if best_ep_micro >= best_micro:
            best_micro = best_ep_micro
            model.save_pretrained(args.out_dir)
            tokenizer.save_pretrained(args.out_dir)
            with open(os.path.join(args.out_dir, "labels.json"), "w", encoding="utf-8") as f:
                json.dump(top_labels, f, indent=2)
            with open(os.path.join(args.out_dir, "threshold.json"), "w", encoding="utf-8") as f:
                json.dump({"threshold": best_thr}, f, indent=2)
            with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "backbone": args.backbone,
                        "loss": args.loss,
                        "train_size": len(train_rows),
                        "val_size": len(val_rows),
                        "num_labels": len(top_labels),
                        "best_epoch": epoch,
                        "best_threshold": best_thr,
                        "best_micro_f1": round(best_ep_micro, 4),
                        "macro_f1": round(macro, 4),
                        "precision_at_1": round(p1, 4),
                        "precision_at_3": round(p3, 4),
                        "precision_at_5": round(p5, 4),
                        "hamming_loss": round(h_loss, 4),
                    },
                    f,
                    indent=2,
                )

    print(f"Saved best weights (micro-F1={best_micro:.4f}) -> {args.out_dir}", flush=True)
    if args.save_drive:
        os.makedirs(args.save_drive, exist_ok=True)
        shutil.copytree(args.out_dir, args.save_drive, dirs_exist_ok=True)
        print(f"Backed up checkpoint -> {args.save_drive}", flush=True)


if __name__ == "__main__":
    main()
