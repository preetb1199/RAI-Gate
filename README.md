# RAI-Gate / Injection-Defense — Audited LoRA SFT & DPO Prompt-Injection Defense Pipeline

<p align="center">
  <strong>Leak-audited LoRA SFT &rarr; FixedDPOTrainer post-training baseline for indirect prompt-injection resilience on BIPIA and ACL 2026 transfer, with SciPy-free statistical release gates.</strong>
</p>

<p align="center">
  <a href="https://github.com/preetb1199/RAI-Gate/actions"><img src="https://img.shields.io/badge/tests-50%20passing-167C80.svg" alt="Tests"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-167C80.svg" alt="MIT License"></a>
  <a href="https://www.preet-baxi.com/RAI-Gate/"><img src="https://img.shields.io/badge/release-v1.0.0-1B365D.svg" alt="v1.0.0"></a>
  <a href="https://www.preet-baxi.com/RAI-Gate/"><img src="https://img.shields.io/badge/project%20webpage-live-3B6EA5.svg" alt="Project Webpage"></a>
</p>

<p align="center">
  <a href="https://www.preet-baxi.com/RAI-Gate/">Project Webpage</a> &middot;
  <a href="docs/RAIGATE_RESEARCH_OVERVIEW.pdf">1-Page Overview (PDF)</a> &middot;
  <a href="docs/MATHEMATICS.md">Mathematical Foundations</a> &middot;
  <a href="docs/ARCHITECTURE.md">Architecture</a> &middot;
  <a href="#offline-quick-start">Quick Start</a>
</p>

---

## Abstract

**RAI-Gate / Injection-Defense (`v1.0`)** is a clean, leak-audited LoRA SFT &rarr; LoRA DPO post-training pipeline targeting indirect prompt-injection defense across BIPIA (`email`, `table`) and ACL 2026 résumé-screening transfer. Beyond standard training scripts, this baseline isolates and repairs three critical failure modes in safety post-training: an up-to-8&times; `trl` DPO gradient-accumulation bug, cross-split BIPIA context leakage, and prevalence-biased stratified judge metrics (`50/50` offline tests passing).

> **Scope Notice:** Releases the audited `injection-defense` training pipeline, `FixedDPOTrainer`, and `injd/stats_v2.py` statistical testing module. Large-scale multi-model GPU safety evaluations remain outside this `v1.0` baseline release.

---

## Architecture & Audited Figures

All four figures below are deterministically regenerated offline (`$0.00` API) via `python3 scripts/regenerate_public_figures.py`:

### End-to-End Post-Training & Statistical Gate Architecture
![RAI-Gate v1.0 Architecture](docs/figures/fig01_architecture_pipeline.png)
*([SVG](docs/figures/svg/fig01_architecture_pipeline.svg) · [PDF](docs/figures/pdf/fig01_architecture_pipeline.pdf))*

### Reproduced TRL DPO Gradient-Accumulation Bug vs. `FixedDPOTrainer`
![DPO Gradient Accumulation Fix](docs/figures/fig02_dpo_grad_accum_bug_vs_fix.png)
*([SVG](docs/figures/svg/fig02_dpo_grad_accum_bug_vs_fix.svg) · [PDF](docs/figures/pdf/fig02_dpo_grad_accum_bug_vs_fix.pdf))*

### Additional Figures (Full Gallery on [Project Webpage](https://www.preet-baxi.com/RAI-Gate/))
- **Fig. 3 — BIPIA Cross-Split Leakage Elimination & Pair Validation Audit:** [PNG](docs/figures/fig03_bipia_leakage_and_pair_audit.png) · [SVG](docs/figures/svg/fig03_bipia_leakage_and_pair_audit.svg) · [PDF](docs/figures/pdf/fig03_bipia_leakage_and_pair_audit.pdf)
- **Fig. 4 — IPW Stratified Cohen's κ Correction & 50-Test Matrix:** [PNG](docs/figures/fig04_statistical_gate_metrics.png) · [SVG](docs/figures/svg/fig04_statistical_gate_metrics.svg) · [PDF](docs/figures/pdf/fig04_statistical_gate_metrics.pdf)

---

## Offline Quick Start ($0.00)

```bash
git clone https://github.com/preetb1199/RAI-Gate.git
cd RAI-Gate
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -q                                     # 50/50 unit, smoke & oracle tests ($0.00)
python3 scripts/regenerate_public_figures.py  # Regenerate all 4 figures
```

## License

Released under the **MIT License** ([`LICENSE`](LICENSE)).
