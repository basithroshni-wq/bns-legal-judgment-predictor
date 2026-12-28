"""
Fine-tunes `law-ai/InLegalBERT` (or `law-ai/InCaseLawBERT`) on multi-label
Indian Legal Statute Identification (IL-TUR/lsi or IN-Abs criminal JSONL).

Phase 5 upgrades:
  - Pre-tokenized in-memory datasets + dynamic padding + num_workers=2 + pin_memory
    for ~3-5x faster epochs on Colab Tesla T4 (`batch_size=32` default)
  - Supports all 100 `IL-TUR/lsi` statutes (`--max-labels 100`)
  - Widened validation threshold grid `[0.20..0.85]` (fixes Phase 4 0.60 ceiling)
  - Full `epoch_history` saved to `metrics.json` for thesis plotting
  - Optional `--test-file` evaluates the best checkpoint ONCE on untouched `lsi_test`
  - Optional `--save-drive` backs up best checkpoint to Google Drive

Usage (Colab Tesla T4 GPU):
    python scripts/train_inlegalbert_charges.py \
      --train-file data/processed/ilsi_train.jsonl \
      --val-file data/processed/ilsi_dev.jsonl \
      --test-file data/processed/ilsi_test.jsonl \
      --max-labels 100 --batch-size 32 --epochs 5
"""
import argparse
import json
import os
import shutil
import time
from collections import Counter
from typing import Dict, List, Tuple


THRESHOLD_GRID = [round(0.20 + 0.05 * i, 2) for i in range(14)]  # 0.20 .. 0.85


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def precision_at_k(probs, gold, k: int) -> float:
    import numpy as np

    k_eff = min(k, probs.shape[1])
    topk = np.argsort(-probs, axis=1)[:, :k_eff]
    hits = 0.0
    for i in range(probs.shape[0]):
        hits += float(gold[i, topk[i]].sum()) / float(k)
    return hits / max(1, probs.shape[0])


def evaluate_probs(probs, gold, threshold: float) -> Dict[str, float]:
    from sklearn.metrics import f1_score, hamming_loss

    preds = (probs >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 2),
        "micro_f1": round(float(f1_score(gold, preds, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(gold, preds, average="macro", zero_division=0)), 4),
        "p_at_1": round(precision_at_k(probs, gold, 1), 4),
        "p_at_3": round(precision_at_k(probs, gold, 3), 4),
        "p_at_5": round(precision_at_k(probs, gold, 5), 4),
        "hamming": round(float(hamming_loss(gold, preds)), 4),
    }


def compute_conformal_report(cal_probs, cal_gold, eval_probs, eval_gold) -> Dict:
    """
    Exact finite-sample Split Conformal Prediction over real held-out IL-TUR/lsi
    statute probabilities (multi-label softmax-normalized primary/any-hit coverage).
    Non-conformity score: s_i = 1 - max_{y in Y_i} p_hat(y | x_i), so a prediction
    set C(x) = {c : p_hat(c|x) >= 1 - q_hat} contains >=1 true statute with
    empirical coverage >= target_coverage on exchangeable test data.
    """
    import math
    import numpy as np

    # Normalize each row into a probability distribution over labels
    cal_p = cal_probs / np.clip(cal_probs.sum(axis=1, keepdims=True), 1e-8, None)
    ev_p = eval_probs / np.clip(eval_probs.sum(axis=1, keepdims=True), 1e-8, None)

    cal_scores = []
    for i in range(cal_p.shape[0]):
        pos_idx = np.where(cal_gold[i] > 0)[0]
        if len(pos_idx) == 0:
            continue
        best_true_p = float(cal_p[i, pos_idx].max())
        cal_scores.append(1.0 - best_true_p)
    cal_scores_arr = np.sort(np.array(cal_scores, dtype=np.float64))
    n_cal = len(cal_scores_arr)

    valid_eval = np.where(eval_gold.sum(axis=1) > 0)[0]
    targets = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    curve = []
    for target in targets:
        level = min(1.0, math.ceil((n_cal + 1) * target) / max(1, n_cal))
        idx = min(n_cal - 1, max(0, int(math.ceil(level * n_cal)) - 1))
        q_hat = float(cal_scores_arr[idx]) if n_cal > 0 else 0.90
        cutoff = max(0.0, 1.0 - q_hat)

        covered = 0
        total_size = 0
        abstained = 0
        for i in valid_eval:
            pred_mask = ev_p[i] >= cutoff
            if not pred_mask.any():
                pred_mask[int(np.argmax(ev_p[i]))] = True
            if (pred_mask & (eval_gold[i] > 0)).any():
                covered += 1
            sz = int(pred_mask.sum())
            total_size += sz
            if sz > 5:
                abstained += 1
        n_ev = max(1, len(valid_eval))
        curve.append({
            "target_coverage": round(target, 2),
            "empirical_coverage": round(covered / n_ev, 4),
            "mean_set_size": round(total_size / n_ev, 3),
            "abstain_rate": round(abstained / n_ev, 4),
            "q_hat": round(q_hat, 4),
        })

    # 10-bin Reliability Diagram for top-1 predicted statute (sigmoid prob vs hit rate)
    top_idx = np.argmax(eval_probs, axis=1)
    top_conf = eval_probs[np.arange(len(eval_probs)), top_idx]
    top_hit = eval_gold[np.arange(len(eval_gold)), top_idx].astype(float)
    n_bins = 10
    bins = []
    ece = 0.0
    n_all = max(1, len(top_conf))
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (top_conf >= lo) & (top_conf < (hi if b < n_bins - 1 else 1.01))
        cnt = int(mask.sum())
        if cnt == 0:
            bins.append({"bin": f"{lo:.1f}-{hi:.1f}", "mean_conf": round((lo + hi) / 2.0, 4), "accuracy": None, "count": 0})
            continue
        avg_c = float(top_conf[mask].mean())
        avg_a = float(top_hit[mask].mean())
        ece += (cnt / n_all) * abs(avg_a - avg_c)
        bins.append({"bin": f"{lo:.1f}-{hi:.1f}", "mean_conf": round(avg_c, 4), "accuracy": round(avg_a, 4), "count": cnt})

    return {
        "evaluation_scheme": "split_conformal_iltur_lsi_dev_to_test",
        "n_cal": int(n_cal),
        "n_cases": int(len(valid_eval)),
        "ece_10bin": round(ece, 4),
        "top1_accuracy": round(float(top_hit.mean()), 4),
        "coverage_curve": curve,
        "reliability_bins": bins,
    }


def predict_loader(model, loader, device: str) -> Tuple:
    import numpy as np
    import torch

    model.eval()
    all_probs, all_gold = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(input_ids=input_ids, attention_mask=mask).logits
            all_probs.append(torch.sigmoid(logits).float().cpu().numpy())
            all_gold.append(batch["labels"].numpy().astype(int))
    return np.vstack(all_probs), np.vstack(all_gold)


def _row_to_text(row: Dict) -> str:
    text = row.get("text", "")
    if isinstance(text, list):
        text = " ".join(str(t) for t in text)
    return str(text)[:3500]


def _pretokenize_split(rows: List[Dict], tokenizer, label2id: Dict[str, int], num_labels: int, max_len: int):
    texts = [_row_to_text(r) for r in rows]
    enc = tokenizer(
        texts,
        truncation=True,
        padding=False,
        max_length=max_len,
    )
    items = []
    for i, r in enumerate(rows):
        lbls = r["labels"] if isinstance(r["labels"], list) else [r["labels"]]
        y = [0.0] * num_labels
        for lbl in lbls:
            idx = label2id.get(str(lbl))
            if idx is not None:
                y[idx] = 1.0
        items.append(
            {
                "input_ids": enc["input_ids"][i],
                "attention_mask": enc["attention_mask"][i],
                "labels": y,
            }
        )
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="data/processed/ilsi_train.jsonl")
    parser.add_argument("--val-file", default="data/processed/ilsi_dev.jsonl")
    parser.add_argument("--test-file", default="", help="Optional untouched test JSONL for final one-shot eval")
    parser.add_argument("--backbone", default="law-ai/InLegalBERT")
    parser.add_argument("--out-dir", default="models/inlegalbert_charges")
    parser.add_argument("--loss", choices=["bce", "weighted_bce", "focal"], default="weighted_bce")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=384)
    parser.add_argument("--max-labels", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--save-drive", default="", help="Optional Google Drive dir to copy best checkpoint")
    args = parser.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import f1_score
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

    test_rows: List[Dict] = []
    if args.test_file and os.path.exists(args.test_file):
        test_rows = load_jsonl(args.test_file)

    # Build top-K label vocabulary from training split only
    lbl_counts: Counter = Counter()
    for r in train_rows:
        lbls = r["labels"] if isinstance(r["labels"], list) else [r["labels"]]
        for lbl in lbls:
            lbl_counts[str(lbl)] += 1
    top_labels = [lbl for lbl, _ in lbl_counts.most_common(args.max_labels)]
    label2id = {lbl: i for i, lbl in enumerate(top_labels)}
    print(
        f"Train={len(train_rows)}, Val={len(val_rows)}, Test={len(test_rows)}, "
        f"NumLabels={len(top_labels)}, Loss={args.loss}, Batch={args.batch_size}, MaxLen={args.max_len}",
        flush=True,
    )

    # Capped inverse-frequency pos_weight for imbalanced multi-label statutes
    n_tr = max(1, len(train_rows))
    pos_counts = np.array([max(1, lbl_counts[lbl]) for lbl in top_labels], dtype=np.float32)
    raw_pw = (n_tr - pos_counts) / pos_counts
    pos_weight = np.clip(raw_pw, 1.0, 15.0)

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    t_tok = time.perf_counter()
    print("Pre-tokenizing splits in memory...", flush=True)
    train_items = _pretokenize_split(train_rows, tokenizer, label2id, len(top_labels), args.max_len)
    val_items = _pretokenize_split(val_rows, tokenizer, label2id, len(top_labels), args.max_len)
    test_items = (
        _pretokenize_split(test_rows, tokenizer, label2id, len(top_labels), args.max_len)
        if test_rows
        else []
    )
    print(f"Pre-tokenization done in {time.perf_counter() - t_tok:.1f}s", flush=True)

    class TokenizedDataset(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            return self.items[idx]

    def collate_dynamic(batch):
        max_b = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attn_masks = []
        labels = []
        for x in batch:
            pad_len = max_b - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad_len)
            attn_masks.append(x["attention_mask"] + [0] * pad_len)
            labels.append(x["labels"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.float32),
        }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_pin = device == "cuda"
    workers = args.num_workers if device == "cuda" else 0

    train_loader = DataLoader(
        TokenizedDataset(train_items),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=use_pin,
        collate_fn=collate_dynamic,
    )
    val_loader = DataLoader(
        TokenizedDataset(val_items),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=workers,
        pin_memory=use_pin,
        collate_fn=collate_dynamic,
    )
    test_loader = (
        DataLoader(
            TokenizedDataset(test_items),
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=workers,
            pin_memory=use_pin,
            collate_fn=collate_dynamic,
        )
        if test_items
        else None
    )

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
    best_thr_global = 0.50
    best_epoch = 1
    best_val_summary: Dict[str, float] = {}
    epoch_history: List[Dict] = []
    os.makedirs(args.out_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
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

        probs, gold = predict_loader(model, val_loader, device)

        # Widen decision threshold search grid [0.20 .. 0.85]
        best_thr, best_ep_micro = 0.50, -1.0
        for thr in THRESHOLD_GRID:
            score = float(f1_score(gold, (probs >= thr).astype(int), average="micro", zero_division=0))
            if score > best_ep_micro:
                best_ep_micro = score
                best_thr = thr

        ep_metrics = evaluate_probs(probs, gold, best_thr)
        mean_loss = round(total_loss / max(1, len(train_loader)), 4)
        ep_sec = round(time.perf_counter() - t_ep, 1)
        ep_record = {
            "epoch": epoch,
            "loss": mean_loss,
            "thr": ep_metrics["threshold"],
            "micro_f1": ep_metrics["micro_f1"],
            "macro_f1": ep_metrics["macro_f1"],
            "p_at_1": ep_metrics["p_at_1"],
            "p_at_3": ep_metrics["p_at_3"],
            "p_at_5": ep_metrics["p_at_5"],
            "hamming": ep_metrics["hamming"],
            "epoch_seconds": ep_sec,
        }
        epoch_history.append(ep_record)

        print(
            f"Epoch {epoch}/{args.epochs} ({ep_sec}s) | loss={mean_loss:.4f} | "
            f"thr={ep_metrics['threshold']:.2f} | micro-F1={ep_metrics['micro_f1']:.4f} | "
            f"macro-F1={ep_metrics['macro_f1']:.4f} | P@1={ep_metrics['p_at_1']:.4f} "
            f"P@3={ep_metrics['p_at_3']:.4f} P@5={ep_metrics['p_at_5']:.4f} | hamming={ep_metrics['hamming']:.4f}",
            flush=True,
        )

        if ep_metrics["micro_f1"] >= best_micro:
            best_micro = ep_metrics["micro_f1"]
            best_thr_global = ep_metrics["threshold"]
            best_epoch = epoch
            best_val_summary = ep_metrics
            model.save_pretrained(args.out_dir)
            tokenizer.save_pretrained(args.out_dir)
            with open(os.path.join(args.out_dir, "labels.json"), "w", encoding="utf-8") as f:
                json.dump(top_labels, f, indent=2)
            with open(os.path.join(args.out_dir, "threshold.json"), "w", encoding="utf-8") as f:
                json.dump({"threshold": best_thr_global}, f, indent=2)

    final_metrics = {
        "dataset": args.train_file,
        "backbone": args.backbone,
        "loss": args.loss,
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "test_size": len(test_rows),
        "num_labels": len(top_labels),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_len": args.max_len,
        "best_epoch": best_epoch,
        "best_threshold": best_thr_global,
        "best_micro_f1": best_val_summary.get("micro_f1", best_micro),
        "macro_f1": best_val_summary.get("macro_f1", 0.0),
        "precision_at_1": best_val_summary.get("p_at_1", 0.0),
        "precision_at_3": best_val_summary.get("p_at_3", 0.0),
        "precision_at_5": best_val_summary.get("p_at_5", 0.0),
        "hamming_loss": best_val_summary.get("hamming", 0.0),
        "epoch_history": epoch_history,
    }

    # One-shot final evaluation on untouched test split using best checkpoint & val-tuned threshold
    if test_loader is not None:
        print(f"\nEvaluating BEST checkpoint (epoch {best_epoch}, thr={best_thr_global:.2f}) on untouched test split ({len(test_rows)} rows)...", flush=True)
        best_model = AutoModelForSequenceClassification.from_pretrained(args.out_dir).to(device)
        v_probs, v_gold = predict_loader(best_model, val_loader, device)
        t_probs, t_gold = predict_loader(best_model, test_loader, device)
        test_metrics = evaluate_probs(t_probs, t_gold, best_thr_global)
        final_metrics["test_metrics"] = test_metrics
        print(
            f"TEST RESULT | thr={test_metrics['threshold']:.2f} | micro-F1={test_metrics['micro_f1']:.4f} | "
            f"macro-F1={test_metrics['macro_f1']:.4f} | P@1={test_metrics['p_at_1']:.4f} "
            f"P@3={test_metrics['p_at_3']:.4f} P@5={test_metrics['p_at_5']:.4f} | hamming={test_metrics['hamming']:.4f}",
            flush=True,
        )
        conformal_rep = compute_conformal_report(v_probs, v_gold, t_probs, t_gold)
        conf_out = os.path.join(args.out_dir, "conformal_iltur_calibration.json")
        with open(conf_out, "w", encoding="utf-8") as f:
            json.dump(conformal_rep, f, indent=2)
        print(
            f"CONFORMAL (dev->test, n={conformal_rep['n_cases']}) | "
            f"ECE(10-bin)={conformal_rep['ece_10bin']:.4f} | top1={conformal_rep['top1_accuracy']:.4f} | "
            f"@0.90={next((c for c in conformal_rep['coverage_curve'] if c['target_coverage']==0.90), {})}",
            flush=True,
        )

    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    print(f"Saved best weights (val micro-F1={best_micro:.4f}) -> {args.out_dir}", flush=True)
    if args.save_drive:
        os.makedirs(args.save_drive, exist_ok=True)
        shutil.copytree(args.out_dir, args.save_drive, dirs_exist_ok=True)
        print(f"Backed up checkpoint -> {args.save_drive}", flush=True)


if __name__ == "__main__":
    main()
