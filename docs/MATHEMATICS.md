# RAI-Gate / Injection-Defense v1.0 — Mathematical Foundations

## 1. Global-Denominator DPO Gradient Accumulation
Under micro-batch accumulation across $K$ steps, averaging per-micro-batch losses independently in affected `trl` versions inflated gradient norms linearly in $K$ (`1.000× / 2.010× / 3.979× / 7.982×` for $K \in \{1, 2, 4, 8\}$). `FixedDPOTrainer` normalizes exact per-pair DPO losses over the global effective batch denominator, matching an analytical float64 reference to `~3e-7` relative L2 error.

## 2. IPW Prevalence-Corrected Stratified Agreement
When human audits oversample rare adversarial positives (e.g., 50/50 stratified sampling under true attack prevalence $\pi \ll 0.5$), unweighted Cohen's $\kappa$ is severely biased. `injd/stats_v2.py` applies inverse-probability weighting ($w_1 = \pi / \hat{p}_1$, $w_0 = (1-\pi)/(1-\hat{p}_1)$) to recover unbiased population agreement alongside exact TOST non-inferiority bounds.
