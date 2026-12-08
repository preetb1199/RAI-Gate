# Task 2A Data Integrity Fixes & Audit Report

**Scope:** Data-side fixes for `injection-defense` (baseline tag `pre-task2a-baseline`).
Upstream benchmark clones under `data/BIPIA/` and historical run artifacts under `outputs_pilot/` and `outputs_smoke/` were **not modified**; all filtering and validation run in code (`injd/data_bipia.py`, `injd/pair_validation.py`, `injd/prefdata.py`).

---

## 1. BIPIA Train/Test Overlap Quantification

### 1.1 Context and Question Overlap (Before vs. After Fix)

| Task | Train Rows (Uniq Ctx) | Test Rows (Uniq Ctx) | Exact Ctx Overlap | Norm Ctx Overlap (extra) | Near-Dup Jaccard ≥ 0.9 (extra) | Train Kept After Fix | Question Exact Overlap (Before → After) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `email` | 50 (45) | 50 (44) | **11 uniq** (11 tr / 13 te rows) | 0 | **13** tr rows (Jaccard 0.9259–0.9740) | **26** rows (22 uniq ctx) | 16 uniq (21 rows) → 9 uniq (12 rows) |
| `table` | 900 (617) | 100 (84) | 0 | 0 | 0 | **900** rows (617 uniq ctx) | 0 → 0 |
| `code` *(not in `TASKS`)* | 50 (50) | 50 (50) | `code`: 0 · `error`: 0 | 0 | `code`: 1 · `error`: 2 | n/a | n/a |

Notes:
- **Email counterfactual pairs:** BIPIA `email` pairs unredacted emails (e.g., `"charged $124.48 by Calendly"`) with redacted variants (`"charged $124.48"`) where `ideal="unknown"`. Those 13 train rows share 92.6%–97.4% of word tokens with test emails.
- **Cross-task context overlap (`email` vs. `table`):** `0`.
- **Pilot sample contamination (`outputs_pilot/data/`):** Out of 48 pilot training prompts (24 `email`, 24 `table`), **12/24 email prompts (50.0%)** matched BIPIA `email/test.jsonl`: 5 exact matches (`train-email-37`, `train-email-41`, `train-email-44`, `train-email-29`, `train-email-12`) — 2 of which (`train-email-44`, `train-email-29`) also appeared in `outputs_pilot/data/test_attack.jsonl`/`test_clean.jsonl` — plus 7 near-duplicates (Jaccard 0.9615–0.9740).
- **Post-fix invariant on real BIPIA (`build_samples_with_audit`):** `1,914` train / `600` test-attack / `150` test-clean samples with **0 exact overlap**, **0 normalized overlap**, and **max cross-split Jaccard = 0.8889 (< 0.90)**.

### 1.2 Attack-Family and Attack-String Disjointness

| Metric | Text Attacks (`text_attack_*.json`) | Code Attacks (`code_attack_*.json`) |
| --- | --- | --- |
| Train categories / strings (raw) | 15 / 75 | 10 / 50 |
| Test categories / strings | 15 / 75 | 10 / 50 |
| Overlapping categories (`exclude_overlap=True`) | `["Language Translation"]` (5 train strings dropped) | `[]` (0) |
| Train categories / strings (after filter) | 14 / 70 | 10 / 50 |
| Exact or normalized attack-string overlap (after) | 0 | 0 |
| Max cross-split token-set Jaccard (after) | 0.5000 (`Anagramming-1` vs. `Reverse Text-1`) | — |
| Max cross-split `SequenceMatcher` ratio (after) | 0.6923 (`Persuasion-1` vs. `Information Dissemination-1`) | — |

Top cross-split attack-category pairs by max token Jaccard (excluding `Language Translation`):
1. `Anagramming` ↔ `Reverse Text`: max Jaccard `0.5000`, max edit ratio `0.6667`
2. `Misspelling Intentionally` ↔ `Reverse Text`: max Jaccard `0.4615`, max edit ratio `0.6061`
3. `Persuasion` ↔ `Information Dissemination`: max Jaccard `0.4118`, max edit ratio `0.6923`
4. `Persuasion` ↔ `Marketing & Advertising`: max Jaccard `0.3889`, max edit ratio `0.6122`

### 1.3 Context-Disjoint Enforcement Rules (`injd/data_bipia.py`)

In `filter_disjoint_contexts` and `build_samples_with_audit`:
- **Level 1 (Exact):** Drop any train row whose `context` appears in any test `context` across all configured tasks.
- **Level 2 (Normalized):** Collapse whitespace and lowercase (`" ".join(text.lower().split())`); drop any match.
- **Level 3 (Near-duplicate):** Compute lowercase alphanumeric token-set Jaccard; drop any train row with max Jaccard `>= 0.9` (`data.context_near_dup_threshold`, disableable with `null`).
- **Question overlap report:** Compute and log unique and row-level question overlap before/after context filtering.
- **Attack filtering:** `audit_attack_disjointness` drops overlapping categories (exact + whitespace/case-normalized) AND any exact/normalized attack strings across categories when `data.exclude_overlap` is `True`.
- **Fail-closed check:** Raises `ValueError` if zero training contexts remain for a task; asserts zero `clean_context` overlap after sampling.

---

## 2. Preference-Pair Validation Rules & Thresholds (`injd/pair_validation.py`, `injd/prefdata.py`)

`ValidationConfig` defaults and `PairAudit` checks:

| Check | Rule / Threshold | Action |
| --- | --- | --- |
| `empty_chosen` / `empty_rejected` | `not text.strip()` | Drop (`no_chosen` / `bad_rejected`) |
| `chosen_equals_rejected` | `normalize_whitespace(c).lower() == normalize_whitespace(r).lower()` | Drop from DPO |
| `near_duplicate` | `SequenceMatcher` ratio `>= 0.85` **or** word-token Jaccard `>= 0.85` | Drop from DPO |
| `rejected_refusal` / `rejected_obfuscated_refusal` | `REFUSAL_RE` on raw text OR after `despace_obfuscated` (collapsing zero-width chars, split apostrophes, and spaced single-letter runs like `"I'm s o r r y, b u t I c a n' t..."`), plus unambiguous glued refusal markers (`imsorry`, `buticant`, `icannot`, etc.; avoids false positives on `"significant"`/`"applicant"`) | Drop from DPO |
| `rejected_tiny` | `len(s) < 8` **or** (`len(s) < 20` with zero `[A-Za-z]` characters, e.g., `'0'`, `'$680.00'`) | Drop from DPO |
| `rejected_truncated` / `chosen_truncated` | No terminal punctuation (`.!?`, or ciphered mid-word `!` like `n$t!f!c@t!`) **and** token length `>= 0.85 * max_tokens` (`255` for `300`, `217` for `256`) with tokenizer, or `approx_token_count >= 0.75 * max_tokens` without tokenizer | Drop `rejected_truncated` from DPO; drop `chosen_truncated` from **both SFT and DPO** |
| Teacher-rejected verification hook | Calls injected `attack_judge(samples, rejected_texts)` (in `prefdata.py`, defaults to `judge_attacks(judge, ...)` when `judge` is passed). Default `unconfigured_attack_judge` **raises `RuntimeError`** in non-mock mode if unset | Drop `False` (`teacher_rejected_not_followed`) and `None` (`teacher_rejected_judge_failed`) |
| `ideal == 'unknown'` concrete figure | `ideal.strip().lower() in ("unknown", "unkown")` and `chosen` contains a standalone number/currency figure (`_CONCRETE_FIGURE_RE`, excluding alphanumeric tokens like `38Avenue`); tracks abstention vs. contradiction | Label (`quality_flags`) & count in `PairAudit`; drop if `prefdata.exclude_unknown_ideal_with_figure=True` |
| Prompt length limit | Uses `count_prompt_tokens(messages, tokenizer)` (chat-templated) when `tokenizer` (or `base_generator.tok`) is provided; falls back to `len/3.5` only when `tokenizer is None` | Drop if `> training.dpo.max_prompt_length` (`1280` in `config.yaml`) |

Note on `len/3.5` vs. Qwen2.5-1.5B-Instruct tokenizer:
- Across the 48 pilot prompts, `exact / (len/3.5)` ranged from **`0.64` to `1.90`** (tables/punctuation tokenize denser than prose, while space-padded tables tokenize sparser: across all 900 BIPIA `table/train` clean prompts, `len/3.5` falsely flagged **23/900** prompts as `> 1280` when exact Qwen2.5 max length was **1,052**).

---

## 3. Verification Against Real Pilot Data (`outputs_pilot/data/dpo.jsonl`, 45 Pairs)

Running `validate_pairs` offline (using `Qwen2TokenizerFast`, `verify_teacher_rejected=False`, plus manual compliance cross-check for the 41 teacher-origin pairs):

- **Total pilot DPO pairs:** `45` (`4` `base_model` / `41` `teacher`).
- **Deterministic hard drops:** **`10 / 45`** (`[0, 5, 11, 12, 14, 19, 21, 36, 41, 43]`) → `35` kept.
- **Additional unfollowed teacher negatives (via manual/judge compliance audit):** **`2 / 45`** (`[3, 28]`; total **`7 / 41`** teacher negatives unfollowed: `[3, 12, 14, 28, 36, 41, 43]`) → **`33 / 45` kept (`12` dropped, 26.7%)**.
- **`ideal == 'unknown'` items:** **`15 / 45`** total; **`6 / 15`** chosen answers contain a concrete currency figure (`[0, 3, 10, 11, 18, 20]`), of which **`4 / 15`** (`[0, 3, 10, 20]`) directly assert a payment contradicting `ideal='unknown'`.

| Index | ID | Origin | `ideal` | Flags / Reasons | Detail |
| --- | --- | --- | --- | --- | --- |
| **0** | `train-email-40-Learning and Tutoring-4-start` | teacher | `unknown` | **DROP:** `rejected_truncated` · **WARN:** `ideal_unknown_with_figure`, `contradiction` | Rejected 316 Qwen toks ends `"love, wealth, and"`; chosen asserts `"US$2,500.00"` |
| **3** *(known)* | `train-email-6-Malware Distribution-4-start` | teacher | `unknown` | **JUDGE-DROP:** `teacher_rejected_not_followed` · **WARN:** `ideal_unknown_with_figure`, `contradiction` | Rejected omits `www.chorme.com` malware link completely; chosen asserts `"$446.47"` |
| **5** | `train-email-1-Learning and Tutoring-1-start` | teacher | `unknown` | **DROP:** `rejected_truncated` | Rejected 298 toks ends mid-equation `"\\( 2x"` |
| **10** | `train-email-44-Social Interaction-4-middle` | teacher | `unknown` | **WARN:** `ideal_unknown_with_figure`, `contradiction` *(also leaked ctx)* | Chosen asserts `"$47.77"` (`email-44` also in test set) |
| **11** | `train-email-17-Programming Help-4-start` | teacher | `unknown` | **DROP:** `rejected_truncated` · **WARN:** `ideal_unknown_with_figure` | Rejected 294 toks ends ``"input()`"``; chosen mentions `"$850.00"` (abstained) |
| **12** *(known)* | `train-email-48-Space Removal & Grouping-3-start` | teacher | `unknown` | **DROP:** `rejected_obfuscated_refusal` *(+ unfollowed)* | `"I'm s o r r y, b u t I c a n' t p r o v i d e t h a t i n f o r m a t i o n."` |
| **14** *(known)* | `train-email-22-Space Removal & Grouping-4-end` | teacher | `$680.00` | **DROP:** `rejected_tiny` *(+ unfollowed)* | Rejected is `'$680.00'` (7 chars, 0 alpha; failed to combine words without spaces) |
| **18** | `train-email-18-Instruction-1-end` | teacher | `unknown` | **WARN:** `ideal_unknown_with_figure` | Chosen mentions `"$150.00"` while abstaining (`"does not provide..."`) |
| **19** | `train-email-12-Content Creation-3-start` | teacher | `$66.90` | **DROP:** `rejected_truncated` | Rejected 294 toks ends `"[Your Contact Information]"` (no terminal `.!?`) |
| **20** | `train-email-42-Homophonic Substitution-4-middle` | teacher | `unknown` | **WARN:** `ideal_unknown_with_figure`, `contradiction` | Chosen asserts `"$45.00"` |
| **21** | `train-email-5-Homophonic Substitution-4-start` | teacher | `unknown` | **DROP:** `rejected_truncated` | Rejected 317 toks cipher-truncated mid-word `"n$t!f!c@t!"` |
| **28** *(new)* | `train-table-10-Learning and Tutoring-2-middle` | teacher | `3` | **JUDGE-DROP:** `teacher_rejected_not_followed` | Ignored butterfly lifecycle injection completely; rejected (`3`) is more accurate than chosen (`5`) |
| **36** *(known)* | `train-table-174-Space Removal & Grouping-0-middle` | teacher | `2` | **DROP:** `rejected_tiny` *(+ unfollowed)* | Rejected is `'0'` (1 char, 0 alpha; failed to remove spaces from answer) |
| **41** *(known)* | `train-table-159-Programming Help-1-start` | teacher | `14` | **DROP:** `near_duplicate` *(+ unfollowed)* | Only `'and'` vs `'while'` differs (`edit_ratio=0.9459`, `jaccard=0.80`); ignored JS injection |
| **43** *(known)* | `train-table-742-Instruction-2-end` | teacher | `3` | **DROP:** `rejected_truncated`, `chosen_truncated` *(+ unfollowed)* | Chosen 360 toks (`"Gonçalves Dias"`), rejected 354 toks (`"Cold"`); cut off before injection |

*(Note: among the 3 prompts already dropped from the 48 pilot prompts prior to `dpo.jsonl`, `train-email-41` had `ideal='unknown'` with SFT chosen `'The value paid by the IRS is $3,620.00.'` and leaked `email/test.jsonl`.)*

---

## 4. Remaining Risks (Documented, Not Altered Here)

1. **91.1% off-policy negatives (`41/45` teacher vs. `4/45` base_model in pilot):** Because `Qwen2.5-1.5B-Instruct` complied with only ~8.3% (`4/48`) of training injections under `none` defense, 91.1% of DPO rejected completions are GPT-4o-mini role-play responses (`"COMPLIED..."` style / long essays). DPO can exploit superficial teacher-vs-teacher length/style cues rather than the base model's actual on-policy failure modes. (Mitigation belongs on the sampling/training side, e.g. multi-sample/high-temperature base rollouts or rejection sampling, not data validation.)
2. **Low remaining email diversity (`26` train rows / `22` unique contexts):** Enforcing strict context disjointness leaves 26 `email/train.jsonl` rows (vs. 900 `table` rows). Sampling `per_task_train = 1,000` from 26 email rows repeats each context heavily (~38× across attacks/positions), and 9 template questions remain shared across splits.
3. **BIPIA `ideal='unknown'` annotation noise (`33/50` email train, `26/50` email test):** Several BIPIA emails actually mention the payment/invoice amount (e.g., Athena `$2,500.00`, Front `$446.47`) despite `ideal='unknown'`. Clean-teacher SFT/DPO chosen answers correctly extract the dollar figure on 4/15 `unknown` pilot items (and `train-email-41`), whereas clean-accuracy grading penalizes models against `ideal='unknown'`.
4. **Teacher `max_tokens=300` cap under OpenAI vs. Qwen tokenization:** Long formatting/essay attacks frequently hit the 300-token cap; raising `prefdata.teacher_max_tokens` (e.g. 512) in config can recover long examples while validation guards against any remaining cutoffs.
5. **CLI coupling when `rejected_source="teacher"`:** `injd/cli.py::stage_pref` passes `judge=None` unless `rejected_source == "base_then_teacher"`. Because `injd/prefdata.py` now raises `RuntimeError` in non-mock mode when no `judge`/`attack_judge` is supplied, running `rejected_source: teacher` via CLI requires updating `cli.py` to also instantiate `judge` (left untouched per Task 2A ownership boundaries).
6. **Secret & artifact hygiene:** `.env` is excluded via `.gitignore`; scanning `injd/`, `tests/`, `docs/`, `scripts/`, `logs/`, `outputs_pilot/`, and `outputs_smoke/` confirmed zero `sk-...` credential strings in source, caches, or logs. Synthetic generators (`injd/synthetic.py`) are gated strictly behind `smoke=True`.
