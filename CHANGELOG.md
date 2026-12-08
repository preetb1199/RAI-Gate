# Changelog — RAI-Gate / Injection-Defense

## v1.0.0 (2026-12) — Public Baseline Release
- Reproduced & fixed `transformers 4.46.3 + trl 0.12.2` DPO gradient-accumulation bug (`FixedDPOTrainer`, `~3e-7` L2 vs. oracle).
- Eliminated BIPIA email cross-split leakage (`50 -> 26` clean contexts) and wired automated preference-pair validation (`100%` catch on known corruptions).
- Added SciPy-free `injd/stats_v2.py` (IPW stratified Kappa, cluster CIs, NaN-safe Holm, exact TOST), 300-DPI figures, 1-page overview PDF, and GitHub Pages site.
- Verified `50/50` automated tests passing.
