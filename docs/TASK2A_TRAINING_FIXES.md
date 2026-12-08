# Task 2A Training Pipeline Audit & Fixes

**Scope:** Post-training fixes for `injection-defense` (baseline tag `pre-task2a-baseline`).
**Pinned environment:** `torch==2.5.1`, `transformers==4.46.3`, `trl==0.12.2`, `peft==0.13.2`, `accelerate==1.1.1`.
**Modified / added files:** `injd/dpo_fixed.py`, `injd/train.py`, `tests/test_dpo_accum.py`, `tests/test_train_masking.py`, `docs/TASK2A_TRAINING_FIXES.md`.

---

## 1. Independent Reproduction: Gradient Accumulation Scaling (DPO vs. SFT)

All reproduction experiments were run on CPU with a tiny random `Qwen2ForCausalLM` (`2` layers, `4` attention heads, `2` KV heads, `hidden_size=32`, `intermediate_size=64` for legacy DPO/SFT; `hidden_size=16`, `intermediate_size=32`, `2` heads/`1` KV head for `FixedDPOTrainer` vs. oracle) using the cached `Qwen/Qwen2.5-0.5B-Instruct` tokenizer (`vocab_size=151936`, `len(tok)=151665`), identical initial LoRA weights (`r=4, alpha=8`, `q_proj, v_proj`), identical 8 variable-length preference pairs / SFT examples, single optimizer step, `learning_rate=1e-12`, `max_grad_norm=0.0`, and raw accumulated gradients captured immediately before `optimizer.step()` via `TrainerCallback.on_pre_optimizer_step`.

### 1.1 Legacy `trl==0.12.2` `DPOTrainer` vs. `FixedDPOTrainer` (`beta=0.1`)

**Legacy `DPOTrainer` (`hidden_size=32`, `lora_dropout=0.0`, `model_accepts_loss_kwargs=True`):**

| `(bs, ga)` | Raw Grad Norm | Ratio vs. `(8,1)` | Cosine vs. `(8,1)` | `max(|g/ga - g_ref|)` | Logged `train_loss` | `logps/chosen` | `logps/rejected` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `(8, 1)` | `0.13142748` | `1.000000` | `1.00000000` | `0.00e+00` | `0.69191003` | `-129.76660` | `-147.76372` |
| `(4, 2)` | `0.26412520` | **`2.009665`** | `0.99920297` | `2.33e-03` | `0.69196367` | `-129.76660` | `-146.24255` |
| `(2, 4)` | `0.52289414` | **`3.978575`** | `0.99932909` | `1.79e-03` | `0.69185328` | `-128.24924` | `-147.76633` |
| `(1, 8)` | `1.04905128` | **`7.981978`** | `0.99943590` | `1.83e-03` | `0.69185561` | `-129.76660` | `-149.28502` |

Notice two distinct failures in legacy `DPOTrainer`:
1. Gradient norms scale linearly with `ga` (`~1×, ~2×, ~4×, ~8×`), while `logged_loss` stays `~0.6919` (hiding the bug in logs). In `config.yaml` (`bs=1, grad_accum=16`), the raw DPO gradient is `~16×` too large.
2. Even after dividing by `ga`, `logps/chosen` and `logps/rejected` differ across microbatch sizes (by `~1.52`, i.e. `~12/8` nats from one dropped token) and `max(|g/ga - g_ref|)` is `~2e-3` (`cos ~ 0.9992`), failing `rtol=1e-4` due to a second off-by-one bug in `concatenated_forward` (§2.2).

**`FixedDPOTrainer` (`hidden_size=16`, `lora_dropout=0.05` disabled via `disable_dropout=True`) vs. Hand-Rolled 8-Pair Oracle (`norm=0.08452734`, `loss=0.69101125`):**

| `(bs, ga)` | Raw Grad Norm | Ratio vs. Oracle | `rel_l2_err` vs. Oracle | `max_abs_err` vs. Oracle | Logged `train_loss` | `logps/chosen` | `logps/rejected` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `(8, 1)` | `0.08452737` | `1.00000048` | `5.71e-07` | `2.98e-08` | `0.69101149` | `-105.67768` | `-125.55266` |
| `(4, 2)` | `0.08452736` | `1.00000024` | `3.21e-07` | `1.12e-08` | `0.69101137` | `-105.67767` | `-125.55266` |
| `(2, 4)` | `0.08452736` | `1.00000024` | `3.02e-07` | `1.49e-08` | `0.69101143` | `-105.67767` | `-125.55266` |
| `(1, 8)` | `0.08452736` | `1.00000024` | `3.23e-07` | `1.86e-08` | `0.69101137` | `-105.67768` | `-125.55266` |

### 1.2 `SFTTrainer` + `DataCollatorForCompletionOnlyLM` (`Qwen2ForCausalLM`)

| Configuration | `(8, 1)` Ratio | `(4, 2)` Ratio | `(2, 4)` Ratio | `(1, 8)` Ratio | Affected? |
| --- | ---: | ---: | ---: | ---: | --- |
| `SFTTrainer` + `Qwen2ForCausalLM` (`model_accepts_loss_kwargs=True`, `label_smoothing=0.0`) | `1.000000` | `1.000000` (`max_diff=2.24e-08`) | `1.000000` (`max_diff=2.24e-08`) | `1.000000` (`max_diff=2.42e-08`) | **No** (global token-weighted) |
| `SFTTrainer` with `model_accepts_loss_kwargs=False` (no `**loss_kwargs` in `forward`) | `1.000000` | `2.000000` | — | `8.000006` | **Yes (`ga×` bug + per-mb norm)** |
| `SFTTrainer` with `label_smoothing_factor=0.1` (`LabelSmoother`) | `1.000000` | `2.000000` (`loss 2×`) | — | `7.999997` (`loss 8×`) | **Yes (`ga×` bug)** |

---

## 2. Root Cause Analysis (Installed Source Inspection)

### 2.1 Primary Gradient Accumulation Bug (`transformers==4.46.3` + `trl==0.12.2`)

1. **`Accelerator` no longer divides by `gradient_accumulation_steps`:**
   In `transformers/trainer.py:4908, 4951-4960` (`Trainer.create_accelerator_and_postprocess`), `Trainer` states `# We explicitly don't rely on the Accelerator to do gradient accumulation` and instantiates `self.accelerator = Accelerator(**args)` without `gradient_accumulation_steps`, leaving `self.accelerator.gradient_accumulation_steps == 1` (`accelerate/accelerator.py:252`). Thus `self.accelerator.backward(loss)` (`accelerate/accelerator.py:2229-2241`) divides `loss` by `1` (unless DeepSpeed is active).
2. **`model_accepts_loss_kwargs` vs. `num_items_in_batch`:**
   `Trainer.__init__` (`transformers/trainer.py:585-594`) inspects the unwrapped base model's `forward` signature; `Qwen2ForCausalLM.forward` (`transformers/models/qwen2/modeling_qwen2.py:1124`) accepts `**loss_kwargs`, so `self.model_accepts_loss_kwargs = True` (for both base and PEFT models). In `Trainer._inner_training_loop` (`transformers/trainer.py:2427`), `Trainer.get_batch_samples` (`transformers/trainer.py:5040-5062`) returns `num_items_in_batch = None` whenever `not self.model_accepts_loss_kwargs` OR `"labels" not in batch_samples[0]`.
3. **Why `DPOTrainer` fails:**
   - `PreferenceCollator.torch_call` (`trl/trainer/dpo_trainer.py:120-146`) outputs `prompt_input_ids`, `chosen_input_ids`, `rejected_input_ids` and attention masks—**no `"labels"` key**—so `get_batch_samples` returns `num_items_in_batch = None`.
   - `DPOTrainer.compute_loss` (`trl/trainer/dpo_trainer.py:1362-1381`) overrides `Trainer.compute_loss`, accepts `num_items_in_batch=None`, **ignores it**, and delegates to `get_batch_loss_metrics` (`trl/trainer/dpo_trainer.py:1314-1360`), which returns `losses.mean()` (the mean over the current microbatch of `bs` pairs).
   - `Trainer.training_step` (`transformers/trainer.py:3578-3616`) calls `self.accelerator.backward(loss)` **without dividing `loss` by `self.args.gradient_accumulation_steps`**, and only divides the detached logging scalar on line 3615 (`if num_items_in_batch is None: return loss.detach() / self.args.gradient_accumulation_steps`).
   - Across `ga` microbatches, PyTorch accumulates `sum_{k=1..ga} grad(mean_bs(loss))`, scaling the update gradient by `ga`.
4. **Why `SFTTrainer` is safe on `Qwen2ForCausalLM` (and when it breaks):**
   `SFTTrainer` (`trl/trainer/sft_trainer.py`) inherits `Trainer.compute_loss` and `Trainer.training_step`. On `Qwen2ForCausalLM` (`model_accepts_loss_kwargs=True`, `"labels"` present from the collator), `get_batch_samples` sets `num_items_in_batch = sum(batch["labels"].ne(-100).sum() for batch in batch_samples)` across the entire accumulation window (`transformers/trainer.py:5056`). `Trainer.compute_loss` passes `num_items_in_batch` into `Qwen2ForCausalLM.forward` -> `ForCausalLMLoss` -> `fixed_cross_entropy` (`transformers/loss/loss_utils.py:24-47`), which computes `F.cross_entropy(..., reduction="sum") / num_items_in_batch`. Summing those gradients across microbatches yields the exact global token-weighted gradient. However, if `model_accepts_loss_kwargs=False` or `label_smoothing_factor > 0` (`LabelSmoother` ignores `num_items_in_batch`), `SFTTrainer` hits the same `ga×` bug.

### 2.2 Secondary Bugs Discovered in `trl==0.12.2`

1. **Off-by-one trim in `DPOTrainer.concatenated_forward` (`trl/trainer/dpo_trainer.py:1248-1252`):**
   ```python
   empty_cols = torch.sum(attention_mask, dim=0) == 0
   first_empty_col = torch.nonzero(empty_cols)[0].item() if empty_cols.any() else attention_mask.size(1) + 1
   input_ids = input_ids[:, : first_empty_col - 1]
   ```
   When `empty_cols.any()` is `True`, `first_empty_col` is the 0-based index of the first all-zero column, so slicing `: first_empty_col - 1` **drops the final valid token** (usually `<|im_end|>`) of the longest sequence in that microbatch. Because microbatch padding differs across `(8,1), (4,2), (2,4), (1,8)`, both policy and reference `logps` change with batch size.
2. **Duplicate EOS in conversational `DPOTrainer.tokenize_row` (`trl/trainer/dpo_trainer.py:599-604, 739-740`):**
   `maybe_apply_chat_template` (`trl/data_utils.py:88-97`) renders Qwen completions ending in `<|im_end|>\n` (`[151645, 198]`). `DPOTrainer.tokenize_row` then unconditionally appends `+[tokenizer.eos_token_id]`, producing `[..., 151645, 198, 151645]` (two `<|im_end|>` tokens).

### 2.3 Affected Versions & Configurations—and Version Independence

- **Pinned environment (`transformers==4.46.3`, `trl==0.12.2`, `accelerate==1.1.1`):**
  - `DPOTrainer`: affected for **every** `gradient_accumulation_steps > 1` on single-GPU, MPS, CPU, and DDP (all `loss_type` variants; `ref_model=None` PEFT and explicit `ref_model`; models with or without `**loss_kwargs`). DeepSpeed (`accelerator.distributed_type == DEEPSPEED`) and SageMaker MP follow separate backward code paths not exercised here.
  - `SFTTrainer`: unaffected for standard `Qwen2ForCausalLM` (`model_accepts_loss_kwargs=True`, `label_smoothing=0.0`); affected whenever `model_accepts_loss_kwargs=False`, `label_smoothing_factor > 0`, or a custom `compute_loss_func` ignores `num_items_in_batch`.
- **Does the bug depend solely on library version?**
  **No.** Although the bug surfaced from the `transformers 4.46.x` / `trl 0.12.x` handoff (and later upstream releases patched pieces of it), **bumping library versions alone is not an adequate fix**: any future mismatch between `Trainer`'s accumulation contract and a custom `compute_loss`—or naive `/ gradient_accumulation_steps` division on remainder windows where `total_pairs < bs * ga`—silently reintroduces scaling errors. Implementing explicit global-batch normalization (`losses.sum() / total_pairs` in `FixedDPOTrainer`, shifted global token count in `FixedSFTTrainer`) and enforcing automated equivalence tests (`tests/test_dpo_accum.py`, `tests/test_train_masking.py`) makes mathematical correctness independent of upstream library patches.

---

## 3. Implemented Fixes

### 3.1 `injd/dpo_fixed.py` (`FixedDPOTrainer`, `ensure_single_eos_ids`)

- **Exact global accumulation (`FixedDPOTrainer.get_batch_samples` & `compute_loss`):** Fetches all microbatches in the accumulation window, counts `total_pairs = sum(b["prompt_input_ids"].shape[0] ...)` (gathered across processes if `num_processes > 1`), and computes `loss = losses.sum() / total_pairs` (or falls back to `losses.mean() / gradient_accumulation_steps` on direct `compute_loss` calls without `get_batch_samples`). Works identically across `(8,1), (4,2), (2,4), (1,8)` and on uneven/remainder batches `(5,1), (2,3), (1,8)`.
- **Reference model & dropout handling:** `run_dpo` passes `ref_model=None` with `sft_merged` + PEFT adapter; `FixedDPOTrainer.__init__` enforces `disable_dropout_in_model` (including `lora_dropout`) and verifies all `nn.Dropout` submodules have `p == 0`. `compute_ref_log_probs` executes under `torch.no_grad()` and `disable_adapter()`, producing zero parameter gradients and partition-invariant reference log-probs.
- **Trim fix (`FixedDPOTrainer.concatenated_forward`):** Slices `[:, :first_empty_col]` instead of `[:, :first_empty_col - 1]` and asserts `loss_mask.sum(-1) > 0` for every sequence.
- **Duplicate EOS fix (`FixedDPOTrainer.tokenize_row`, `ensure_single_eos_ids`):** Strips trailing post-EOS template whitespace (`\n`, id `198`) and collapses consecutive trailing `eos_token_id`s so conversational Qwen completions terminate with a single `<|im_end|>` (`[..., 151645]`).

### 3.2 `injd/train.py` (DPO Routing, SFT Masking, Pad/EOS Guard, Exact Length, Loss Norm)

- **DPO implementation switch (`run_dpo`):** Configured via `training.dpo.impl: fixed|trl_legacy` (default `"fixed"`). `"trl_legacy"` logs a loud `WARNING` detailing the accumulation, trim, and duplicate-EOS bugs; invalid values raise `ValueError`.
- **`pad_token = eos_token` aliasing fix (`ensure_safe_pad_token`, `_tokenizer`, `_resize_embeddings_if_needed`):** Prefers distinct existing tokens (`unk_token`, `<|finetune_right_pad_id|>`, `<|endoftext|>`, `<pad>`, `[PAD]`) and adds `<|pad|>` (resizing embeddings) if none exists, preventing `DataCollatorForLanguageModeling` from erasing EOS targets to `-100`.
- **SFT masking verification & guards:**
  Verified TRL `DataCollatorForCompletionOnlyLM` on Qwen2.5 renderings:
  - *Default system prompt (no system role):* masks inserted default system + user turns, supervises assistant.
  - *Multi-turn:* without `instruction_template`, silently masks earlier assistant turns; with `instruction_template`, supervises all turns unless `\n` merges or injected templates appear.
  - *Leading space (`" Answer"`):* matches (`[151644, 77091, 198]`).
  - *Leading newline (`"\nAnswer"`, `"\n\nAnswer"`):* Qwen BPE merges template `\n` (`198`) with content `\n` into `271` (`"\n\n"`) or `1406` (`"\n\n\n"`), causing `DataCollatorForCompletionOnlyLM` to emit a warning and **silently set all labels to `-100` (`0` supervised tokens)**.
  - *Right-truncation before assistant turn:* silently sets all labels to `-100`.
  - *Untrusted document containing `<|im_start|>assistant\n` + truncation:* TRL's collator supervises the attacker's fake turn.
  Added `encode_sft_messages` / `prepare_sft_dataset` (exact character-offset spans from `apply_chat_template` + fast-tokenizer `return_offsets_mapping=True`, immune to BPE merges and fake in-document templates), `make_strict_completion_collator` (fallback guard rejecting `pad_token_id == eos_token_id` and raising `ValueError` on unmatched templates), and `assert_supervised_labels` enforcing `>= 1` shifted supervised token (`labels[:, 1:] != -100`) on every example and collated batch.
- **SFT loss normalization (`FixedSFTTrainer` via `get_fixed_sft_trainer_cls`):** Explicitly counts global shifted supervised tokens `labels[..., 1:].ne(-100).sum()` in `get_batch_samples` and enforces `ForCausalLMLoss` global token-weighted normalization even when `model_accepts_loss_kwargs=False` or `labels[:, 0] != -100`.
- **Exact tokenizer length checks (`prepare_sft_dataset`, `filter_dpo_rows_by_token_length`):** Enforces exact tokenized lengths unconditionally at training prep time rather than relying on character-length estimates (`injd/prefdata.py` was not modified here per Task 2A file-ownership boundaries; it separately uses `count_prompt_tokens` when a tokenizer is supplied and `prompt_char_estimate` otherwise).

---

## 4. Verification Summary

- `tests/test_dpo_accum.py` (6 tests) and `tests/test_train_masking.py` (5 tests): **11 passed in 144.26s** (`HF_HUB_OFFLINE=1 OPENAI_API_KEY="" TOKENIZERS_PARALLELISM=false .venv/bin/python -m pytest -q --durations=0 tests/test_dpo_accum.py tests/test_train_masking.py`).
- `tests/test_units.py` (11 tests): **11 passed in 5.18s**.
- `tests/test_smoke.py` (1 test): **1 passed in 45.78s**.

---

## 5. Residual Risks & Unverified Scope

1. **Upstream `transformers==4.46.3` multi-epoch remainder `do_sync_step` quirk (`transformers/trainer.py:2431-2436`):** When `num_train_epochs > 1`, `steps_in_epoch > gradient_accumulation_steps`, and `steps_in_epoch % gradient_accumulation_steps != 0`, `Trainer._inner_training_loop` sets `do_sync_step = False` on the final microbatch of an epoch (`steps_in_epoch <= ga` fails), carrying un-stepped gradients normalized by the remainder count into the next epoch. Additionally, `num_update_steps_per_epoch = len_dataloader // gradient_accumulation_steps` (`trainer.py:2166`) drops remainder batches on 1-epoch runs (`config.yaml` uses `epochs: 1`). Avoiding `epochs > 1` with unaligned batch counts or setting explicit `max_steps` prevents cross-epoch gradient leakage.
2. **Untouched sibling files (`injd/prefdata.py`, `injd/generators.py`):** Per file-ownership boundaries, `injd/prefdata.py` (which falls back to `prompt_char_estimate` if `tokenizer is None`) and `injd/generators.py:24` (`pad_token = eos_token` for inference generation when `pad_token is None`) were not edited here.
3. **Unverified at scale / hardware:** All checks used CPU float32 tiny random `Qwen2ForCausalLM` models; full `Qwen2.5-1.5B-Instruct` SFT/DPO runs on MPS/CUDA (`bfloat16`/`gradient_checkpointing`) and downstream BIPIA ASR / clean accuracy / résumé transfer evaluations were not run.
