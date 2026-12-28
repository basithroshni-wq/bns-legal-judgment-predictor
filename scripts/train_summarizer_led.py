"""
Long-document legal summariser fine-tuning script using
`nsi319/legal-led-base-16384` (16k-token Longformer Encoder-Decoder) on `IN-Abs`.

Phase 5 upgrades:
  - Gradient accumulation (`--grad-accum 4`), gradient clipping (`1.0`), FP16 AMP
  - Cosine warmup LR schedule, validation loss tracking per epoch
  - Configurable `--max-samples 1000`, `--max-input 2048` (fits smoothly on T4)
  - Optional `--save-drive` checkpoint backup

Usage (Colab Tesla T4 GPU):
    python scripts/train_summarizer_led.py \
      --train-file data/processed/inabs_train.jsonl \
      --val-file data/processed/inabs_validation.jsonl \
      --max-samples 1000 --max-input 2048 --grad-accum 4 --epochs 2 \
      --save-drive /content/drive/MyDrive/bns_models/legal_led_inabs
"""
import argparse
import json
import os
import shutil
import time
from typing import Dict, List


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="data/processed/inabs_train.jsonl")
    parser.add_argument("--val-file", default="data/processed/inabs_validation.jsonl")
    parser.add_argument("--backbone", default="nsi319/legal-led-base-16384")
    parser.add_argument("--out-dir", default="models/legal_led_inabs")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-input", type=int, default=2048)
    parser.add_argument("--max-target", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--max-val-samples", type=int, default=100)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--save-drive", default="", help="Optional Google Drive dir to copy best checkpoint")
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_cosine_schedule_with_warmup

    train_rows = load_jsonl(args.train_file)[: args.max_samples]
    val_rows: List[Dict] = []
    if args.val_file and os.path.exists(args.val_file):
        val_rows = load_jsonl(args.val_file)[: args.max_val_samples]

    print(
        f"Legal-LED fine-tuning: train={len(train_rows)}, val={len(val_rows)}, "
        f"max_input={args.max_input}, max_target={args.max_target}, grad_accum={args.grad_accum}, epochs={args.epochs}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSeq2SeqLM.from_pretrained(args.backbone).to(device)
    model.config.use_cache = False

    class InAbsDataset(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            it = self.items[idx]
            enc = tokenizer(
                it["document"], truncation=True, max_length=args.max_input, return_tensors="pt"
            )
            tgt = tokenizer(
                it["summary"], truncation=True, max_length=args.max_target, return_tensors="pt"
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

    train_loader = DataLoader(InAbsDataset(train_rows), batch_size=1, shuffle=True)
    val_loader = DataLoader(InAbsDataset(val_rows), batch_size=1, shuffle=False) if val_rows else None

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_opt_steps = max(1, (len(train_loader) * args.epochs) // max(1, args.grad_accum))
    scheduler = get_cosine_schedule_with_warmup(opt, int(0.1 * total_opt_steps), total_opt_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_val_loss = float("inf")
    history = []
    os.makedirs(args.out_dir, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_tr = 0.0
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                loss = model(**batch).loss / max(1, args.grad_accum)
            scaler.scale(loss).backward()
            total_tr += float(loss.item()) * max(1, args.grad_accum)

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
                scheduler.step()
                opt.zero_grad(set_to_none=True)

        mean_tr = round(total_tr / max(1, len(train_loader)), 4)

        mean_val = None
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                        val_loss += float(model(**batch).loss.item())
            mean_val = round(val_loss / max(1, len(val_loader)), 4)

        ep_sec = round(time.perf_counter() - t0, 1)
        history.append({"epoch": ep, "train_loss": mean_tr, "val_loss": mean_val, "epoch_seconds": ep_sec})
        print(f"Epoch {ep}/{args.epochs} ({ep_sec}s) | train_loss={mean_tr:.4f} | val_loss={mean_val}", flush=True)

        score = mean_val if mean_val is not None else mean_tr
        if score <= best_val_loss:
            best_val_loss = score
            model.config.use_cache = True
            model.save_pretrained(args.out_dir)
            tokenizer.save_pretrained(args.out_dir)
            model.config.use_cache = False

    with open(os.path.join(args.out_dir, "train_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "backbone": args.backbone,
                "train_samples": len(train_rows),
                "val_samples": len(val_rows),
                "max_input": args.max_input,
                "max_target": args.max_target,
                "grad_accum": args.grad_accum,
                "epochs": args.epochs,
                "best_score_loss": best_val_loss,
                "epoch_history": history,
            },
            f,
            indent=2,
        )
    print(f"Saved fine-tuned Legal-LED weights -> {args.out_dir}", flush=True)
    if args.save_drive:
        os.makedirs(args.save_drive, exist_ok=True)
        shutil.copytree(args.out_dir, args.save_drive, dirs_exist_ok=True)
        print(f"Backed up Legal-LED checkpoint -> {args.save_drive}", flush=True)


if __name__ == "__main__":
    main()
