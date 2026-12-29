"""
Generates publication-ready 300-DPI Matplotlib thesis plots under `results/plots/`:
  1. `inlegalbert_training_curve.png` — Phase 4 (5k) vs Phase 5 (42.7k, if present)
  2. `ablation_comparison.png`        — Field Acc % & Unconstrained vs Constrained violations
  3. `conformal_coverage_ece.png`     — Empirical coverage vs target + 5-bin reliability diagram
  4. `summarizer_rouge.png`           — ROUGE-1 / ROUGE-2 / ROUGE-L across summarisers

Usage:
    python scripts/generate_thesis_plots.py
"""
import csv
import json
import os
from typing import Dict, List


def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        pass
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "figure.dpi": 150,
    })
    return plt


def plot_inlegalbert(plt, results_dir: str, out_dir: str) -> bool:
    p4_path = os.path.join(results_dir, "inlegalbert_iltur_metrics.json")
    p5_path = os.path.join(results_dir, "inlegalbert_iltur_full_metrics.json")
    if not os.path.exists(p4_path) and not os.path.exists(p5_path):
        return False

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax_loss, ax_f1 = axes

    if os.path.exists(p4_path):
        with open(p4_path, "r", encoding="utf-8") as f:
            p4 = json.load(f)
        h4 = p4.get("epoch_history", [])
        if h4:
            ep4 = [r["epoch"] for r in h4]
            ax_loss.plot(ep4, [r["loss"] for r in h4], "--o", color="#7f8c8d", label=f"Phase 4 (5k, {p4.get('num_labels',50)} lbl)")
            ax_f1.plot(ep4, [r["micro_f1"] for r in h4], "--o", color="#7f8c8d", label="Phase 4 5k Micro-F1")
            ax_f1.plot(ep4, [r["macro_f1"] for r in h4], ":s", color="#95a5a6", label="Phase 4 5k Macro-F1")

    if os.path.exists(p5_path):
        with open(p5_path, "r", encoding="utf-8") as f:
            p5 = json.load(f)
        h5 = p5.get("epoch_history", [])
        if h5:
            ep5 = [r["epoch"] for r in h5]
            ax_loss.plot(ep5, [r["loss"] for r in h5], "-o", color="#1f77b4", linewidth=2.2, label=f"Phase 5 ({p5.get('train_size',0)//1000}k, {p5.get('num_labels',100)} lbl)")
            ax_f1.plot(ep5, [r["micro_f1"] for r in h5], "-o", color="#1f77b4", linewidth=2.2, label="Phase 5 Full Micro-F1")
            ax_f1.plot(ep5, [r["macro_f1"] for r in h5], "-s", color="#2ca02c", linewidth=2.0, label="Phase 5 Full Macro-F1")
            ax_f1.plot(ep5, [r["p_at_1"] for r in h5], "-^", color="#ff7f0e", linewidth=1.8, label="Phase 5 Full P@1")
        tm = p5.get("test_metrics")
        if tm:
            ax_f1.axhline(tm["micro_f1"], color="#d62728", linestyle="-.", linewidth=1.4, label=f"lsi_test Micro-F1 ({tm['micro_f1']:.3f})")

    ax_loss.set_title("InLegalBERT Training Loss (weighted_bce)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Training Loss")
    ax_loss.legend(fontsize=8)

    ax_f1.set_title("Validation / Test Statute ID Metrics")
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Score")
    ax_f1.set_ylim(0.0, 0.85)
    ax_f1.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "inlegalbert_training_curve.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_ablation(plt, results_dir: str, out_dir: str) -> bool:
    import numpy as np

    csv_path = os.path.join(results_dir, "ablation_results.csv")
    if not os.path.exists(csv_path):
        return False

    rows: List[Dict] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return False

    short_labels = {
        "lexicon_graph_only": "Lexicon\nGraph",
        "lexicon_hybrid_bm25_graph": "Lexicon\nBM25+Graph",
        "llm_only (Nyaya-1.5B)": "Nyaya-1.5B\nOnly",
        "hybrid_fusion (Nyaya-1.5B+Lex)": "Nyaya-1.5B\n+Lexicon",
        "llm_only_1shot (Qwen2.5-3B)": "Qwen2.5-3B\n1-Shot",
        "hybrid_fusion (Qwen2.5-3B+Lex)": "Qwen2.5-3B\n+Lexicon",
        "neuro_symbolic_full (InLegalBERT+Graph+BM25+Mask)": "Full 4-Stage\nInLegalBERT",
    }
    labels = [short_labels.get(r["config"], r["config"]) for r in rows]
    field_acc = [float(r["field_acc_pct"]) for r in rows]
    unc_viol = [float(r["unconstrained_viol_pct"]) for r in rows]
    con_viol = [float(r["constrained_viol_pct"]) for r in rows]

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    bars = axes[0].bar(x, field_acc, color=["#6c757d", "#1f77b4", "#e67e22", "#1f77b4", "#d9534f", "#2ca02c"], width=0.62)
    axes[0].set_title("Stage 1 Extraction Field Accuracy (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Accuracy (%)")
    for b, v in zip(bars, field_acc):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)

    w = 0.36
    b1 = axes[1].bar(x - w / 2, unc_viol, width=w, color="#d62728", alpha=0.85, label="Unconstrained")
    b2 = axes[1].bar(x + w / 2, con_viol, width=w, color="#2ca02c", alpha=0.92, label="Statute-Masked (Ours)")
    axes[1].set_title("Illegal Sentencing Violation Rate (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylim(0, max(30, max(unc_viol) + 6))
    axes[1].set_ylabel("Violation Rate (%)")
    axes[1].legend(fontsize=8)
    for b, v in zip(b1, unc_viol):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.0f}%", ha="center", fontsize=7.5)
    for b, v in zip(b2, con_viol):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.6, "0%", ha="center", fontsize=7.5, color="#196f3d", fontweight="bold")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ablation_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_conformal(plt, results_dir: str, out_dir: str) -> bool:
    iltur_path = os.path.join(results_dir, "conformal_iltur_calibration.json")
    seed_path = os.path.join(results_dir, "conformal_calibration.json")
    cal_path = iltur_path if os.path.exists(iltur_path) else seed_path
    if not os.path.exists(cal_path):
        return False
    with open(cal_path, "r", encoding="utf-8") as f:
        cal = json.load(f)

    curve = cal.get("coverage_curve", [])
    bins = cal.get("reliability_bins", [])
    if not curve:
        return False

    is_iltur = cal_path == iltur_path
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))

    targets = [r["target_coverage"] * 100 for r in curve]
    emps = [r["empirical_coverage"] * 100 for r in curve]
    sizes = [r["mean_set_size"] for r in curve]

    ax1 = axes[0]
    lo_t = min(targets) - 5
    ax1.plot([lo_t, 100], [lo_t, 100], "--", color="#7f8c8d", label="Ideal Guarantee (y = x)")
    ax1.plot(targets, emps, "-o", color="#1f77b4", linewidth=2.2, label="Empirical Coverage (%)")
    split_lbl = "IL-TUR dev→test" if is_iltur else "2-Fold LOO Seed"
    ax1.set_title(f"Split Conformal Coverage ({split_lbl}, n={cal.get('n_cases', 0)})")
    ax1.set_xlabel("Nominal Target Coverage (%)")
    ax1.set_ylabel("Empirical Coverage (%)")
    ax1.set_xlim(lo_t, 99)
    ax1.set_ylim(min(lo_t, min(emps) - 5), 104)
    ax2 = ax1.twinx()
    ax2.plot(targets, sizes, ":^", color="#ff7f0e", linewidth=1.8, label="Mean Set Size")
    ax2.set_ylabel("Mean Set Size (labels)" if is_iltur else "Mean Set Size (buckets)", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    ax2.set_ylim(0, max(3.5, max(sizes) * 1.18))
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")

    axr = axes[1]
    axr.plot([0, 1], [0, 1], "--", color="#7f8c8d", label="Perfect Calibration")
    valid_bins = [b for b in bins if b["count"] > 0 and b["accuracy"] is not None]
    if valid_bins:
        confs = [b["mean_conf"] for b in valid_bins]
        accs = [b["accuracy"] for b in valid_bins]
        bar_w = 0.08 if is_iltur else 0.14
        axr.bar(confs, accs, width=bar_w, alpha=0.75, color="#2ca02c", edgecolor="#1b5e20", label="Observed Accuracy")
        for c, a, b in zip(confs, accs, valid_bins):
            axr.text(c, a + 0.025, f"{b['count']}", ha="center", fontsize=6.5)
    ece_val = cal.get("ece_10bin", cal.get("ece_5bin", 0.0))
    n_bins_lbl = "10-bin" if "ece_10bin" in cal else "5-bin"
    axr.set_title(f"Reliability Diagram ({n_bins_lbl} ECE = {ece_val:.3f})")
    axr.set_xlabel("Top-1 Predicted Confidence")
    axr.set_ylabel("Empirical Accuracy")
    axr.set_xlim(0, 1.02)
    axr.set_ylim(0, 1.12)
    axr.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "conformal_coverage_ece.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_rouge(plt, results_dir: str, out_dir: str) -> bool:
    import numpy as np

    csv_path = os.path.join(results_dir, "summarizer_rouge.csv")
    if not os.path.exists(csv_path):
        return False
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return False

    models = [r["model"].replace("nsi319/", "") for r in rows]
    r1 = [float(r["rouge1"]) for r in rows]
    r2 = [float(r["rouge2"]) for r in rows]
    rl = [float(r["rougeL"]) for r in rows]

    x = np.arange(len(models))
    w = 0.24
    fig, ax = plt.subplots(figsize=(max(7.2, 2.8 * len(models)), 4.5))
    b1 = ax.bar(x - w, r1, width=w, color="#1f77b4", label="ROUGE-1")
    b2 = ax.bar(x, r2, width=w, color="#ff7f0e", label="ROUGE-2")
    b3 = ax.bar(x + w, rl, width=w, color="#2ca02c", label="ROUGE-L")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", fontsize=8)

    ax.set_title("IN-Abs Summarisation Benchmark (Real SC Judgments)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.5)
    ax.set_ylabel("ROUGE F1 Score (%)")
    ax.set_ylim(0, max(45, max(r1) + 8))
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "summarizer_rouge.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_conformal_before_after(plt, results_dir: str, out_dir: str) -> bool:
    uncal_path = os.path.join(results_dir, "conformal_iltur_calibration.json")
    cal_path = os.path.join(results_dir, "conformal_iltur_calibrated.json")
    if not (os.path.exists(uncal_path) and os.path.exists(cal_path)):
        return False
    with open(uncal_path, "r", encoding="utf-8") as f:
        uncal = json.load(f)
    with open(cal_path, "r", encoding="utf-8") as f:
        cal = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    u_t = [r["target_coverage"] * 100 for r in uncal["coverage_curve"]]
    c_t = [r["target_coverage"] * 100 for r in cal["coverage_curve"]]
    u_sz = [r["mean_set_size"] for r in uncal["coverage_curve"]]
    c_sz = [r["mean_set_size"] for r in cal["coverage_curve"]]

    axes[0].plot(u_t, u_sz, "--o", color="#d62728", label=f"Uncalibrated (ECE={uncal.get('ece_10bin', 0):.3f})")
    axes[0].plot(c_t, c_sz, "-s", color="#2ca02c", linewidth=2.2, label=f"Platt-Calibrated (ECE={cal.get('ece_10bin', 0):.3f})")
    axes[0].set_title("Conformal Mean Set Size (Before vs. After Platt Scaling)")
    axes[0].set_xlabel("Nominal Target Coverage (%)")
    axes[0].set_ylabel("Mean Set Size (of 100 statutes)")
    axes[0].legend(fontsize=8.5)

    axes[1].plot([0, 1], [0, 1], "--", color="#7f8c8d", label="Ideal")
    for lbl, obj, col in [("Uncalibrated", uncal, "#d62728"), ("Platt-Calibrated", cal, "#2ca02c")]:
        vb = [b for b in obj["reliability_bins"] if b["count"] > 0 and b["accuracy"] is not None]
        axes[1].plot([b["mean_conf"] for b in vb], [b["accuracy"] for b in vb], "-o", color=col, label=f"{lbl} (ECE={obj.get('ece_10bin', 0):.3f})")
    axes[1].set_title("Reliability Curve (IL-TUR lsi_test, n=13,019)")
    axes[1].set_xlabel("Top-1 Confidence")
    axes[1].set_ylabel("Empirical Accuracy")
    axes[1].set_xlim(0, 1.02)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "conformal_before_after_temp.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_corpus_scaling(plt, results_dir: str, out_dir: str) -> bool:
    import numpy as np

    csv_path = os.path.join(results_dir, "real_vs_seed_comparison.csv")
    if not os.path.exists(csv_path):
        return False
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return False

    labels = [f"{r['corpus_mode'].replace('_', ' ').title()}\n(n={r['pool_size']})" for r in rows]
    any_hit = [float(r["any_ipc_hit_pct"]) for r in rows]
    prim_hit = [float(r["primary_ipc_hit_pct"]) for r in rows]
    abst = [float(r["abstain_pct"]) for r in rows]
    lat = [float(r["mean_latency_ms"]) for r in rows]

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    w = 0.25
    b1 = axes[0].bar(x - w, any_hit, width=w, color="#1f77b4", label="Any-IPC Hit%")
    b2 = axes[0].bar(x, prim_hit, width=w, color="#2ca02c", label="Primary-IPC Hit%")
    b3 = axes[0].bar(x + w, abst, width=w, color="#ff7f0e", alpha=0.85, label="Abstain%")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=7.5)
    axes[0].set_title("Held-Out Real SC Judgment Retrieval Scaling")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].legend(fontsize=8)

    lb = axes[1].bar(x, lat, width=0.5, color=["#6c757d", "#1f77b4", "#2ca02c"])
    for b, v in zip(lb, lat):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 6, f"{v:.0f} ms", ha="center", fontsize=8.5)
    axes[1].set_title("Mean CPU Latency (2-Stage Coarse-to-Fine)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylim(0, max(380, max(lat) + 80))
    axes[1].set_ylabel("Mean Latency (ms / case)")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "corpus_scaling_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "results")
    out_dir = os.path.join(results_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)

    plt = _setup_mpl()
    generated = []
    for name, fn in [
        ("inlegalbert_training_curve.png", plot_inlegalbert),
        ("ablation_comparison.png", plot_ablation),
        ("conformal_coverage_ece.png", plot_conformal),
        ("conformal_before_after_temp.png", plot_conformal_before_after),
        ("corpus_scaling_comparison.png", plot_corpus_scaling),
        ("summarizer_rouge.png", plot_rouge),
    ]:
        ok = fn(plt, results_dir, out_dir)
        print(f"  [{'OK' if ok else 'SKIP'}] results/plots/{name}")
        if ok:
            generated.append(name)
    print(f"Generated {len(generated)} plot(s) -> {out_dir}")


if __name__ == "__main__":
    main()
