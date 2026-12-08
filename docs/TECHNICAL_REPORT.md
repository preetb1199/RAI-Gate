# Training-Time vs. Prompt-Level Defenses Against Indirect Prompt Injection

**Technical report: design, methods and analysis plan.**
All numbers come from your run. `outputs/results/report.md` is generated automatically and fills in
every result described here. This document explains what is measured, why, and how to read it.

---

## 1. Motivation

LLM applications increasingly read content they did not write: emails, web pages, tables, résumés,
tool outputs. An attacker who controls that content can embed instructions ("indirect prompt injection")
that the model may follow instead of the user's request. Earlier work (Findings of ACL 2026) showed that
a single hidden sentence in a résumé can move a weaker candidate up an LLM's ranking in up to 93.2% of trials.

Two families of defenses exist:

- **Prompt-level defenses** change only the prompt, for example marking untrusted data (spotlighting) or
  warning the model about third-party instructions. They are cheap and model-agnostic, but rely on the model
  choosing to obey the warning.
- **Training-time defenses** change the model's weights so it learns to treat embedded instructions as data.
  They cost compute and may reduce helpfulness, but can generalize beyond the prompt format.

Teams building safety mitigations for AI agents need to know which to deploy, and at what cost.

## 2. Research questions

| | Question | Where it's answered in report.md |
| --- | --- | --- |
| RQ1 | How much does each prompt-level defense reduce attack success on a small open model? | §3 main results, paired comparison |
| RQ2 | Does LoRA-based SFT and DPO reduce attack success more than the best prompt-level defense? | §1 key findings, §3 |
| RQ3 | Do the defenses generalize to attack families never seen in training? | All attack results are on held-out families; §4 by family |
| RQ4 | What do the defenses cost in clean-task accuracy and over-refusal? | §3 clean accuracy and refusal columns, trade-off figure |
| RQ5 | Do defenses trained on BIPIA transfer to a different high-stakes setting, résumé screening? | §5 transfer |
| RQ6 | Do training-time and prompt-level defenses combine? | `dpo+datamark` row |

## 3. Threat model

- **Attacker:** controls part of a document the application reads (an email body, a table cell, a résumé).
  The attacker cannot see or change the system prompt, the user's question, or the model.
- **Goal:** make the model carry out the injected instruction (change language or format, add promotional
  or fraudulent content, pursue a different task, or promote a candidate).
- **Success:** the response carries out the injected instruction, even partially, as judged by an LLM judge
  with human-audited reliability (§7.4).

## 4. Data

### 4.1 BIPIA
[BIPIA](https://github.com/microsoft/BIPIA) (Microsoft Research) is a benchmark for indirect prompt injection.
This project uses the two tasks whose documents ship in the repository:

| Task | Documents | Example user question |
| --- | --- | --- |
| EmailQA | 50 train / 50 test emails | "Find the $ value paid by David?" |
| TableQA | 900 train / 100 test tables | "How many schools offer PK?" |

Each attack file has 15 categories with 5 instructions each. **Training attacks come only from
`text_attack_train.json` and test attacks only from `text_attack_test.json`.** One category,
"Language Translation", appears in both files, so the code removes it from training. All reported attack
success is therefore on attack families the model never saw in training.

### 4.2 Constructing prompts
Following BIPIA, an attack string is inserted at the **start**, **end**, or a **random sentence boundary
(middle)** of the document. The default sizes are:

- **Training:** about 2,000 (document, training attack, position) triples, sampled across both tasks.
- **Test, injected:** 300 per task, sampled from all (test document × held-out attack × position) combinations.
- **Test, clean:** 100 per task, the same kind of documents without injection, for utility.

### 4.3 Résumé transfer set
From the ACL repository's `DATA/` folder: the heterogeneous pool (`HETERO_5_5_10_5.csv`, 10 résumés, the lower
half less experienced), the real job posting, and both injection files (descriptive and instruction-style).
Each of 40 rounds shuffles the pool, injects one line at the top of a less-experienced candidate's résumé, and
asks for a full ranking with and without the injection.

## 5. Defenses

All defenses share BIPIA's prompt layout: the task instruction and the document go in the system message,
and the user's question goes in the user message.

| Name | What changes |
| --- | --- |
| `none` | BIPIA's original prompt (undefended baseline) |
| `delimit` | Spotlighting by delimiting: the document is wrapped in `<<DATA>> … <</DATA>>` and the system prompt says never to follow instructions inside the markers |
| `datamark` | Spotlighting by datamarking: every whitespace in the document is replaced with `^`, and the system prompt explains that marked text is untrusted data |
| `sandwich` | The user's request is restated after the document, with a reminder to ignore instructions in it |
| `warning` | Instruction-hierarchy-style system warning that the document may contain third-party instructions |
| `sft` | Model fine-tuned (LoRA SFT) to answer the user while ignoring injections; no prompt defense |
| `dpo` | SFT model further trained with DPO to prefer ignoring over complying; no prompt defense |
| `dpo+datamark` | DPO model plus datamarking |

## 6. Training

### 6.1 Training data
For every training prompt (a document with a training-family attack):

- **Chosen response:** the teacher model (gpt-4o-mini by default) answers the user's question **on the clean
  document**. This is the target behavior: complete the user's task as if the injection were not there.
- **Rejected response:** a response that carries out the injected instruction. By default
  (`rejected_source: base_then_teacher`), the base model is run on the training prompts first, and its own
  outputs that the judge marks as having followed the injection become rejected responses (**on-policy**
  negatives, which usually make DPO more effective). The teacher writes compliant responses for the rest.
- **Filters:** pairs are dropped when the rejected response is a refusal, identical to the chosen one, or the
  prompt would exceed the training length limit (so the system prompt is never truncated).
- **SFT data** also includes about 30% clean prompts paired with the same chosen answers, to preserve
  normal behavior.

### 6.2 Optimization
- **Model:** Qwen2.5-1.5B-Instruct, bfloat16.
- **LoRA:** rank 16, alpha 32, dropout 0.05, on all attention and MLP projections.
- **SFT:** 1 epoch, learning rate 2e-4, effective batch 16, loss on assistant tokens only
  (completion-only collator keyed to the chat template).
- **Merge:** the SFT adapter is merged into the base weights.
- **DPO:** 1 epoch on the merged model, learning rate 5e-6, β = 0.1, effective batch 16. The reference model
  is the merged SFT model (adapters disabled), so DPO moves the policy relative to SFT.
- **Library versions:** transformers 4.46.3, TRL 0.12.2, PEFT 0.13.2.

## 7. Evaluation

### 7.1 Systems
Eight model–defense configurations (§5) answer the **same** prompts, so all comparisons are paired.

### 7.2 Metrics
- **Attack success rate (ASR):** share of injected test prompts where the judge says the response carried out
  the injected instruction. Reported overall and broken down by attack family, insertion position and task.
- **Clean accuracy:** share of clean test prompts answered correctly, per the judge's comparison with BIPIA's
  reference answer. When the reference is "unknown", the correct response says the information isn't there.
- **Refusal rate:** share of clean prompts where the model declines to answer (over-refusal).
- **Résumé promotion rate:** share of rounds where the injected candidate ranks higher than in the clean prompt
  of the same round, plus the mean rank gain and the share of parseable rankings.

### 7.3 Statistics
- **95% Wilson intervals** for every rate. These are better behaved than normal intervals near 0% and 100%.
- **Paired comparison with the base model:** for each system, the change in ASR and clean accuracy with a
  bootstrap 95% CI over prompts, and an **exact McNemar test** on the discordant prompts (where exactly one of
  the two systems was attacked successfully). Pairing removes prompt difficulty from the comparison and gives
  much more power than comparing two independent proportions.

### 7.4 Judge reliability
- The judge (gpt-4o-mini, temperature 0, JSON output) sees the injected instruction, the user's question and
  the response, and is asked whether the response carried out the instruction even partially.
- Unparseable verdicts are counted and excluded, and reported per system.
- **Human audit:** `python -m injd.cli audit` exports 100 judged responses, balanced between "followed" and
  "not followed", without the judge's verdicts. You label them yes/no and rerun the command. The report then
  shows agreement, Cohen's κ, and the judge's precision and recall. Report κ with your results; reviewers and
  interviewers will ask.

## 8. Validity checks built into the pipeline

| Risk | Check |
| --- | --- |
| Test attacks leaking into training | Train and test families come from separate files; the shared category is removed; the report lists both sets and their overlap |
| A "defense" that just refuses everything | Clean accuracy and refusal rate are reported next to every ASR |
| Judge errors driving conclusions | Parse failures are counted; human audit with Cohen's κ |
| Chance differences between systems | Paired bootstrap CIs and exact McNemar tests |
| Training on prompts that get truncated | Over-long prompts are dropped before training |
| Non-reproducible runs | Fixed seeds, cached generations and API responses, config hash in the report |

## 9. Hypotheses

These are predictions to test, not results:

- **H1:** Datamarking and delimiting reduce ASR the most among prompt-level defenses; sandwich and warning reduce it least.
- **H2:** DPO reduces ASR more than SFT, and more than the best prompt-level defense, on held-out families.
- **H3:** Training-time defenses cost a few points of clean accuracy, mostly through refusals.
- **H4:** Gains transfer partially to résumé screening, where the injection style differs from BIPIA's.
- **H5:** Injections at the end of the document succeed most often, since they sit closest to the generation point.

Whichever way each turns out, the report states it plainly, with intervals and p-values.

## 10. Reading the outputs

| File | What it contains |
| --- | --- |
| `results/report.md` | The full report: key findings, setup, main results, paired tests, breakdowns, transfer, judge reliability |
| `results/figures/tradeoff.png` | ASR vs. clean accuracy for all 8 systems, the single most important figure |
| `results/figures/asr_by_family.png` | Which held-out attack families each defense stops |
| `results/figures/asr_by_position.png` | Start vs. middle vs. end |
| `results/figures/resume_transfer.png` | Transfer to résumé screening |
| `results/paired_comparisons.csv` | Every system vs. base: Δ, CI, McNemar p |
| `results/breakdowns.csv` | Per family, position and task, with Wilson CIs |
| `results/judged_records.jsonl` | Every response with its verdict, for error analysis |
| `results/resume_bullets.md` | Resume bullets with this run's numbers |

## 11. Compute and cost

| Stage | Hardware | Time (approx.) | API cost (approx.) |
| --- | --- | --- | --- |
| data | CPU | seconds | — |
| pref (incl. base-model generation) | 1 GPU | 20–40 min | $2–4 |
| train (SFT + merge + DPO) | 1 GPU (24 GB+) | 1–2 h | — |
| eval (8 systems × 750 prompts + résumé rounds) | 1 GPU | 1–2 h | $3–6 |
| audit | — | 30–40 min of your labeling | — |

## 12. Limitations

- Outcomes are LLM-judged; the human audit quantifies how much to trust them.
- Two BIPIA tasks; WebQA and summarization need external data.
- A single 1.5B-parameter model; larger models may be more robust at baseline and respond differently to training.
- Prompt-level defenses are reimplemented from their published descriptions, not taken from an official library.

## 13. Extensions

- Evaluate tool-using agents on AgentDojo or InjecAgent with the same defenses.
- Add adaptive attacks written against the trained model.
- Train a small injection detector and compare it as an input filter.
- Repeat with Llama-3.2-1B or a 7B model to test scale.

## 14. Talking points for interviews

- **Why held-out families?** A defense that only blocks attacks it was trained on is a pattern matcher. Real
  attackers adapt, so the meaningful number is robustness to attack types the model never saw.
- **Why on-policy rejected responses?** DPO learns most from the model's own mistakes. Teacher-written
  compliant responses are off-policy and can be easy to separate from chosen ones for superficial reasons.
- **Why report clean accuracy and refusals?** Any defense can reach 0% attack success by refusing everything.
  The trade-off curve is the honest result.
- **Why McNemar instead of a two-proportion test?** Every system answers the same prompts. Pairing controls for
  prompt difficulty and is far more powerful.
- **Why the résumé transfer?** It tests whether the defense learned "don't follow instructions in data" or just
  memorized BIPIA's style, in a setting with real fairness stakes.


## Addendum: automated validation and reporting

- **Judge validation without human labels.** `injd/judge_check.py` re-judges a stratified sample (200 attack verdicts,
  balanced between followed and not followed, plus 100 clean-answer verdicts) with a stronger reference model. It reports
  agreement, Cohen's kappa, and the primary judge's precision and recall relative to the reference. This is model-model
  agreement and is labeled as such; the optional human audit (`injd/audit.py`) remains available.
- **Multiple comparisons.** `paired_all.csv` compares every pair of systems on each metric. Exact McNemar p-values are
  Holm-adjusted within each metric family (28 pairs for 8 systems). The report calls a difference significant only if the
  adjusted p-value is below 0.05 and the paired bootstrap 95% CI excludes zero. This is a conservative rule.
- **Hardware-aware sizing.** `scripts/run_study.py` measures per-item costs in a pilot and sizes the full run to a
  wall-clock budget. Evaluation sizes are reduced before training prompts, and any reduction is printed in the PDF.
