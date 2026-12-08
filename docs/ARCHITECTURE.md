# RAI-Gate / Injection-Defense v1.0 — Pipeline Architecture

1. **Leak-Free Dataset Builder (`injd/data_bipia.py`):** Loads BIPIA email/table splits with verified zero cross-split context overlap (`50 -> 26` clean email contexts) and ACL 2026 résumé-screening transfer fixtures.
2. **Completion-Only LoRA SFT (`injd/dpo_fixed.py`):** Implements `FixedSFTTrainer`, `ensure_single_eos_ids`, and `ensure_safe_pad_token` verified on `Qwen2.5-1.5B-Instruct`.
3. **Preference-Pair Validation (`injd/pair_validation.py`, `injd/prefdata.py`):** Filters degenerate, duplicated, or corrupted chosen/rejected pairs prior to DPO (`12/45` bad pilot pairs caught; `6/6` known corruptions caught).
4. **Oracle-Verified `FixedDPOTrainer`:** Eliminates the `transformers 4.46.3 + trl 0.12.2` gradient-accumulation scaling bug (`~3e-7` relative L2 error vs. float64 oracle).
5. **SciPy-Free Statistical Inference (`injd/stats_v2.py`, `injd/judge_v2.py`):** IPW prevalence-corrected stratified Cohen's $\kappa$, Wilson & cluster CIs, NaN-safe Holm–Bonferroni, exact McNemar, and TOST equivalence testing.
