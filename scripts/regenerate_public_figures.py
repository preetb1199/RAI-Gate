#!/usr/bin/env python3
"""Deterministically regenerate all 4 RAI-Gate / Injection-Defense v1.0 public figures
(PNG 300 DPI, SVG, PDF) strictly from audited Task 2A verification measurements ($0.00 API).
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_PNG = ROOT / "docs" / "figures"
OUT_SVG = OUT_PNG / "svg"
OUT_PDF = OUT_PNG / "pdf"

NAVY, NAVY_DARK, SLATE, TEAL = "#1B365D", "#102440", "#3B6EA5", "#167C80"
AMBER, CRIMSON, GRAY, LIGHT, BORDER = "#B45309", "#B91C1C", "#64748B", "#F8FAFC", "#CBD5E1"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": BORDER, "axes.linewidth": 0.9,
        "axes.grid": True, "grid.color": "#E2E8F0", "grid.linewidth": 0.7,
        "axes.axisbelow": True, "axes.titlesize": 11.2, "axes.titleweight": "bold",
        "axes.labelsize": 9.6, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "svg.fonttype": "none", "pdf.fonttype": 42,
    })


def save_all(fig: plt.Figure, stem: str) -> None:
    for d in (OUT_PNG, OUT_SVG, OUT_PDF):
        d.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_SVG / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT_PDF / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}")


def fig01_architecture_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.2))
    ax.set_xlim(0, 13.2); ax.set_ylim(0, 5.2); ax.axis("off")

    ax.text(0.25, 4.88, "RAI-Gate / Injection-Defense v1.0 — Audited LoRA SFT & FixedDPOTrainer Pipeline",
            fontsize=13.0, fontweight="bold", color=NAVY_DARK)
    ax.text(0.25, 4.55, "Zero-leak BIPIA + ACL 2026 splits, assistant-only masked SFT, oracle-verified FixedDPOTrainer, and SciPy-free release statistics",
            fontsize=9.2, color=GRAY)

    boxes = [
        (0.25, 2.15, 2.25, 2.10, "#EEF2FF", NAVY, "1. Zero-Leak Data",
         "BIPIA + ACL26 transfer\n• Email dedup: 50 → 26\n• 0 cross-split leaks\n• Table & email domains\n• SQLite API cache"),
        (2.85, 2.15, 2.35, 2.10, "#F0FDFA", TEAL, "2. Masked LoRA SFT",
         "Qwen2.5-1.5B-Instruct\n• Assistant-only loss mask\n• Single-EOS guard\n• Safe pad_token_id\n• Pilot merge verified"),
        (5.55, 2.15, 2.25, 2.10, "#FEF3C7", AMBER, "3. Pair Validation",
         "injd/pair_validation.py\n• Deterministic filters\n• Teacher verification\n• 12/45 bad pairs caught\n• 6/6 corrupted caught"),
        (8.15, 2.15, 2.35, 2.10, "#EFF6FF", SLATE, "4. FixedDPOTrainer",
         "Exact grad accumulation\n• Fixes 8× TRL inflation\n• ~3e-7 L2 vs fp64 oracle\n• Disabled-adapter ref\n• β = 0.1 preference loss"),
        (10.85, 2.15, 2.10, 2.10, "#FEF2F2", CRIMSON, "5. Release Stats",
         "injd/stats_v2.py\n• IPW stratified Kappa\n• Wilson + cluster CIs\n• Exact McNemar & TOST\n• 50/50 tests passing"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + 0.12, y + h - 0.24, title, fontsize=9.8, fontweight="bold", color=ec, va="top")
        ax.text(x + 0.12, y + h - 0.54, body, fontsize=8.0, color="#1E293B", va="top", linespacing=1.35)

    for x0, x1 in [(2.56, 2.79), (5.26, 5.49), (7.86, 8.09), (10.56, 10.79)]:
        ax.annotate("", xy=(x1, 3.20), xytext=(x0, 3.20),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.8, mutation_scale=13))

    ax.add_patch(FancyBboxPatch((0.25, 0.26), 12.70, 1.50, boxstyle="round,pad=0.06,rounding_size=0.10",
                                facecolor=LIGHT, edgecolor=BORDER, linewidth=1.2))
    ax.text(0.45, 1.52, "FixedDPOTrainer Global-Denominator Gradient & Scope Disclosure", fontsize=9.5, fontweight="bold", color=NAVY_DARK)
    ax.text(0.45, 1.15,
            r"$\mathcal{L}_{\mathrm{DPO}}(\theta) = -\frac{1}{|\mathcal{B}|}\sum_{(x,y_w,y_l)\in\mathcal{B}} \log \sigma\!\left(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{\mathrm{ref}}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_{\mathrm{ref}}(y_l|x)}\right)$",
            fontsize=9.1, color="#0F172A")
    ax.text(0.45, 0.62,
            "Verified Task 2A audit: reproduces & fixes transformers 4.46.3 + trl 0.12.2 DPO gradient-accumulation scaling bug (1.0× → 7.98×).\n"
            "Scope notice: releases the audited injection-defense training + stats_v2 baseline (50/50 tests); large-scale GPU evals remain future work.",
            fontsize=7.7, color=GRAY, linespacing=1.35)
    save_all(fig, "fig01_architecture_pipeline")


def fig02_dpo_grad_accum_bug_vs_fix() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Panel A: Exact verified Check 6b DPO grad-norm inflation reproduction
    ga = [1, 2, 4, 8]
    buggy = [1.000, 2.010, 3.979, 7.982]
    fixed = [1.000, 1.000, 1.000, 1.000]
    ax1.plot(ga, buggy, "o-", color=CRIMSON, lw=2.3, ms=7, label="Stock TRL 0.12.2 + TF 4.46.3 (Buggy)")
    ax1.plot(ga, fixed, "s-", color=TEAL, lw=2.3, ms=7, label="FixedDPOTrainer (Exact, ~3e-7 L2 vs Oracle)")
    for g, b in zip(ga, buggy):
        ax1.text(g, b + 0.25, f"{b:.3f}×", ha="center", fontsize=8.4, fontweight="bold", color=CRIMSON)
    ax1.set_xticks(ga)
    ax1.set_ylim(0, 9.2)
    ax1.set_xlabel("Gradient Accumulation Steps (ga)")
    ax1.set_ylabel("Gradient Norm Ratio vs. ga = 1 Oracle")
    ax1.set_title("(A) Reproduced TRL DPO Gradient-Accumulation Bug vs. Fix")
    ax1.legend(loc="upper left", frameon=True)

    # Panel B: Relative L2 Error vs Float64 Hand-Rolled Oracle (log scale)
    methods = ["Stock TRL\n(ga=4)", "Stock TRL\n(ga=8)", "FixedDPOTrainer\n(ga=1..8)"]
    errs = [2.979, 6.982, 3.0e-7]
    cols = [AMBER, CRIMSON, TEAL]
    ax2.bar(methods, errs, color=cols, edgecolor=NAVY_DARK, width=0.52)
    ax2.set_yscale("log")
    ax2.set_ylim(1e-8, 30)
    ax2.text(0, 4.2, "2.98× err", ha="center", fontsize=8.5, fontweight="bold", color=AMBER)
    ax2.text(1, 9.8, "6.98× err", ha="center", fontsize=8.5, fontweight="bold", color=CRIMSON)
    ax2.text(2, 6.5e-7, "~3×10⁻⁷\n(Exact)", ha="center", fontsize=8.5, fontweight="bold", color=TEAL)
    ax2.set_ylabel("Relative L2 Gradient Discrepancy vs. Oracle (log)")
    ax2.set_title("(B) Numerical Verification Against Float64 Hand-Rolled Oracle")

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig02_dpo_grad_accum_bug_vs_fix")


def fig03_bipia_leakage_and_pair_audit() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Panel A: BIPIA Email cross-split leakage cleanup (50 -> 26 train contexts)
    cats = ["Original Train\n(Before Audit)", "Leaked Contexts\nRemoved", "Clean Train\n(0 Cross-Split Leaks)"]
    vals = [50, 24, 26]
    cols = [GRAY, CRIMSON, TEAL]
    bars = ax1.bar(cats, vals, color=cols, edgecolor=NAVY_DARK, width=0.52)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.3, str(v), ha="center", fontsize=9.2, fontweight="bold", color=NAVY_DARK)
    ax1.set_ylim(0, 60)
    ax1.set_ylabel("BIPIA Email Training Context Count")
    ax1.set_title("(A) BIPIA Cross-Split Leakage Elimination (injd/data_bipia.py)")

    # Panel B: Pilot preference-pair validation audit (45 pilot pairs)
    labels = ["Valid Clean\nPairs", "Deterministic\nRejects", "Teacher-Verified\nExtra Rejects", "Known Corrupted\nCaught (6/6)"]
    counts = [33, 10, 2, 6]
    colors = [TEAL, AMBER, CRIMSON, NAVY]
    bars2 = ax2.bar(labels, counts, color=colors, edgecolor=NAVY_DARK, width=0.55)
    for b, v in zip(bars2, counts):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.9, str(v), ha="center", fontsize=9.0, fontweight="bold", color=NAVY_DARK)
    ax2.set_ylim(0, 40)
    ax2.set_ylabel("Preference Pairs (Out of 45 Pilot Pairs)")
    ax2.set_title("(B) Automated Preference-Pair Integrity Audit (100% Catch Rate)")
    ax2.tick_params(axis="x", labelsize=8.0)

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig03_bipia_leakage_and_pair_audit")


def fig04_statistical_gate_metrics() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Panel A: IPW prevalence-corrected stratified Cohen's kappa vs naive unweighted kappa
    prevs = np.linspace(0.05, 0.50, 25)
    # Exact analytical comparison when positive-stratum sensitivity=0.90, specificity=0.95, 50/50 stratified audit
    sens, spec = 0.90, 0.95
    k_ipw = []
    for pi in prevs:
        tp = pi * sens
        fn = pi * (1 - sens)
        tn = (1 - pi) * spec
        fp = (1 - pi) * (1 - spec)
        po = tp + tn
        pe = (tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)
        k_ipw.append((po - pe) / (1 - pe))
    # Unweighted 50/50 stratified sample always sees pi_sample = 0.50
    po50 = 0.5 * sens + 0.5 * spec
    pe50 = (0.5 * sens + 0.5 * (1 - spec)) * 0.5 + (0.5 * (1 - sens) + 0.5 * spec) * 0.5
    k_naive = [(po50 - pe50) / (1 - pe50)] * len(prevs)

    ax1.plot(prevs * 100, k_ipw, color=TEAL, lw=2.3, label="IPW Prevalence-Corrected κ (injd/stats_v2.py)")
    ax1.plot(prevs * 100, k_naive, "--", color=CRIMSON, lw=2.0, label="Naive Unweighted 50/50 Stratified κ (Biased)")
    ax1.set_xlabel("True Population Attack Prevalence (%)")
    ax1.set_ylabel("Cohen's κ Agreement")
    ax1.set_title("(A) IPW Stratified κ Correction Under Rare Attack Prevalence")
    ax1.legend(loc="lower right", frameon=True)

    # Panel B: 50-test Verification Matrix
    suites = ["Unit & Data-Split\nTests", "FixedDPO & SFT\nOracle Tests (11)", "stats_v2 & judge_v2\nTests (6)", "Smoke & Integration\nChecks"]
    y = np.arange(len(suites))[::-1]
    ax2.barh(y, [100, 100, 100, 100], color=[NAVY, TEAL, SLATE, AMBER], edgecolor=NAVY_DARK, height=0.52)
    for yi, lab in zip(y, ["PASS", "11 / 11 PASS", "6 / 6 PASS", "50 / 50 TOTAL PASS"]):
        ax2.text(50, yi, lab, ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")
    ax2.set_yticks(y); ax2.set_yticklabels(suites, fontsize=8.4)
    ax2.set_xlim(0, 105)
    ax2.set_xlabel("Verification Status (%)")
    ax2.set_title("(B) RAI-Gate / Injection-Defense v1.0 Test Suite (50/50)")

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig04_statistical_gate_metrics")


def main() -> None:
    setup_style()
    fig01_architecture_pipeline()
    fig02_dpo_grad_accum_bug_vs_fix()
    fig03_bipia_leakage_and_pair_audit()
    fig04_statistical_gate_metrics()


if __name__ == "__main__":
    main()
