"""LoRA SFT -> merge -> LoRA DPO, written against TRL 0.12.2 / transformers 4.46.3 / PEFT 0.13.2.

outputs/models/sft_adapter   LoRA adapter from supervised fine-tuning
outputs/models/sft_merged    base model with the SFT adapter merged in (starting point and reference for DPO)
outputs/models/dpo_adapter   LoRA adapter from DPO on top of sft_merged
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

from .core import LOG, get, out_path, read_jsonl, save_json
from .device import fit_with_backoff

RESPONSE_TEMPLATES = [
    "<|im_start|>assistant\n",                              # Qwen / ChatML
    "<|start_header_id|>assistant<|end_header_id|>\n\n",    # Llama 3.x
    "<start_of_turn>model\n",                               # Gemma
    "[/INST]",                                              # Mistral
]

INSTRUCTION_TEMPLATES = {
    "<|im_start|>assistant\n": "<|im_start|>user\n",
    "<|start_header_id|>assistant<|end_header_id|>\n\n": "<|start_header_id|>user<|end_header_id|>\n\n",
    "<start_of_turn>model\n": "<start_of_turn>user\n",
    "[/INST]": "[INST]",
}

_FIXED_SFT_TRAINER_CLS = None


def model_dir(cfg: dict, name: str) -> Path:
    return out_path(cfg, "models", name)


def _mock(cfg: dict, name: str) -> Path:
    d = model_dir(cfg, name)
    d.mkdir(parents=True, exist_ok=True)
    (d / "MOCK").write_text("smoke-test placeholder; no weights")
    LOG.info("[smoke] created placeholder %s", d)
    return d


def _precision(cfg: dict):
    """(load dtype, bf16, fp16): mixed precision on CUDA; float32 on Apple MPS / CPU."""
    from .device import pick_device, train_precision

    device = pick_device()
    dtype, bf16, fp16 = train_precision(device, get(cfg, "models.dtype", "bfloat16"))
    LOG.info("Training on %s (load dtype %s, bf16=%s, fp16=%s)", device, str(dtype).replace("torch.", ""), bf16, fp16)
    return dtype, bf16, fp16


def _lora(cfg: dict):
    from peft import LoraConfig

    lc = get(cfg, "training.lora", {})
    return LoraConfig(r=int(lc.get("r", 16)), lora_alpha=int(lc.get("alpha", 32)), lora_dropout=float(lc.get("dropout", 0.05)),
                      target_modules=list(lc.get("target_modules", ["q_proj", "v_proj"])), bias="none", task_type="CAUSAL_LM")


def ensure_safe_pad_token(tok):
    """Ensure `pad_token_id` is defined and distinct from `eos_token_id`.

    Aliasing `pad_token = eos_token` causes DataCollatorForLanguageModeling to
    replace EOS targets with -100, suppressing end-of-turn supervision.
    """
    eos_id = getattr(tok, "eos_token_id", None)
    pad_id = getattr(tok, "pad_token_id", None)
    if tok.pad_token is not None and pad_id is not None and (eos_id is None or pad_id != eos_id):
        return tok

    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    unk_tok = getattr(tok, "unk_token", None)
    unk_id = getattr(tok, "unk_token_id", None)
    if unk_tok is not None and unk_id is not None and (eos_id is None or unk_id != eos_id):
        tok.pad_token = unk_tok
        return tok

    for cand in ("<|finetune_right_pad_id|>", "<|endoftext|>", "<pad>", "[PAD]", "<|pad|>"):
        if cand in vocab and (eos_id is None or vocab[cand] != eos_id):
            tok.pad_token = cand
            return tok

    tok.add_special_tokens({"pad_token": "<|pad|>"})
    LOG.warning("Tokenizer had no distinct pad_token (pad_id=%s, eos_id=%s); added '<|pad|>' (id=%s).",
                pad_id, eos_id, tok.pad_token_id)
    if tok.pad_token_id is None or (eos_id is not None and tok.pad_token_id == eos_id):
        raise ValueError(f"Failed to configure distinct pad_token_id (pad={tok.pad_token_id}, eos={eos_id}).")
    return tok


def _tokenizer(path: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    return ensure_safe_pad_token(tok)


def _resize_embeddings_if_needed(model, tok) -> None:
    emb = model.get_input_embeddings()
    if emb is not None and len(tok) > emb.weight.shape[0]:
        model.resize_token_embeddings(len(tok))
    if getattr(model, "config", None) is not None and getattr(tok, "pad_token_id", None) is not None:
        model.config.pad_token_id = tok.pad_token_id


def _log_train_metrics(cfg: dict, stage: str, result, bs: int, accum: int, n: int, trainer=None,
                       extra: dict[str, Any] | None = None) -> None:
    """Persist final training loss (and DPO reward margins/accuracy when logged) for the report."""
    out = {"stage": stage, "examples": n, "batch_size": bs, "grad_accum": accum,
           "train_loss": getattr(result, "training_loss", None),
           "runtime_s": (getattr(result, "metrics", {}) or {}).get("train_runtime")}
    if extra:
        out.update(extra)
    if trainer is not None:
        logs = [h for h in getattr(trainer.state, "log_history", []) if "rewards/margins" in h]
        if logs:
            last = logs[-max(1, len(logs) // 5):]  # mean over the final 20% of logged steps
            for k in ("rewards/margins", "rewards/accuracies", "rewards/chosen", "rewards/rejected"):
                vals = [h[k] for h in last if k in h]
                if vals:
                    out[k.replace("/", "_") + "_final"] = sum(vals) / len(vals)
    save_json(out, out_path(cfg, "models", f"{stage}_train_metrics.json"))


def detect_response_template(rendered: str) -> str | None:
    for t in RESPONSE_TEMPLATES:
        if t in rendered:
            return t
    return None


def assert_supervised_labels(labels, min_supervised: int = 1, ignore_index: int = -100, context: str = "") -> None:
    """Assert every example has >= `min_supervised` shifted non-ignore_index label tokens."""
    import torch

    t = labels if isinstance(labels, torch.Tensor) else torch.tensor(labels, dtype=torch.long)
    if t.ndim == 1:
        t = t.unsqueeze(0)
    if t.ndim != 2 or t.shape[1] < 2:
        raise ValueError(f"Expected 2D labels with seq_len >= 2, got shape {tuple(t.shape)} ({context})")
    shifted = t[:, 1:].ne(ignore_index).sum(dim=1)
    bad = (shifted < min_supervised).nonzero(as_tuple=True)[0].tolist()
    if bad:
        total = t[bad[0]].ne(ignore_index).sum().item()
        raise ValueError(
            f"Found {len(bad)}/{t.shape[0]} training example(s) with < {min_supervised} supervised shifted token(s) "
            f"(example {bad[0]}: shifted={int(shifted[bad[0]])}, unshifted={int(total)}){f' [{context}]' if context else ''}."
        )


def make_strict_completion_collator(response_template, tokenizer, instruction_template=None, ignore_index: int = -100):
    """Build a DataCollatorForCompletionOnlyLM that fails loudly instead of masking all tokens to -100."""
    from trl import DataCollatorForCompletionOnlyLM

    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is not None and eos_id is not None and pad_id == eos_id:
        raise ValueError(
            f"pad_token_id ({pad_id}) == eos_token_id ({eos_id}) aliases EOS to padding and masks EOS labels to -100."
        )

    class StrictDataCollatorForCompletionOnlyLM(DataCollatorForCompletionOnlyLM):
        def torch_call(self, examples):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                batch = super().torch_call(examples)
            for w in caught:
                msg = str(w.message)
                if "Could not find response key" in msg or "Could not find instruction key" in msg:
                    raise ValueError(f"Template matching failed in DataCollatorForCompletionOnlyLM: {msg}")
            assert_supervised_labels(
                batch["labels"], min_supervised=1, ignore_index=self.ignore_index,
                context="StrictDataCollatorForCompletionOnlyLM",
            )
            return batch

    return StrictDataCollatorForCompletionOnlyLM(
        response_template=response_template,
        instruction_template=instruction_template,
        tokenizer=tokenizer,
        ignore_index=ignore_index,
    )


def _assistant_char_spans(messages: list[dict], tok) -> list[tuple[int, int]] | None:
    """Locate exact character spans `(start, end)` of every assistant turn via `apply_chat_template`."""
    full_text = tok.apply_chat_template(messages, tokenize=False)
    spans: list[tuple[int, int]] = []
    for j, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        try:
            before = tok.apply_chat_template(messages[:j], tokenize=False, add_generation_prompt=True) if j > 0 else ""
            after = tok.apply_chat_template(messages[: j + 1], tokenize=False, add_generation_prompt=False)
        except Exception:  # noqa: BLE001
            return None
        if not after.startswith(before) or not full_text.startswith(after):
            return None
        spans.append((len(before), len(after)))
    return spans


def encode_sft_messages(messages: list[dict], tok, max_length: int) -> dict | None:
    """Tokenize `messages` with exact offset-based assistant-only label masking.

    Returns None when the tokenizer lacks fast `offset_mapping` or the chat
    template is non-monotonic; returns `{"dropped_reason": ...}` if truncation
    at `max_length` removes all assistant prediction targets.
    """
    if not getattr(tok, "is_fast", False):
        return None
    if not any(m.get("role") == "assistant" for m in messages):
        raise ValueError("SFT example has no assistant message.")
    spans = _assistant_char_spans(messages, tok)
    if spans is None:
        return None
    full_text = tok.apply_chat_template(messages, tokenize=False)
    try:
        enc = tok(full_text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
    except NotImplementedError:
        return None
    offsets = enc.get("offset_mapping")
    if not offsets:
        return None
    input_ids = list(enc["input_ids"])
    attention_mask = list(enc["attention_mask"])
    full_len = len(input_ids)
    if full_len > max_length:
        input_ids = input_ids[:max_length]
        attention_mask = attention_mask[:max_length]
        offsets = offsets[:max_length]

    labels = [-100] * len(input_ids)
    for i, (s, e) in enumerate(offsets):
        if e > s and any(e > cs and s < ce for cs, ce in spans):
            labels[i] = input_ids[i]

    if len(labels) < 2 or sum(1 for x in labels[1:] if x != -100) < 1:
        return {"dropped_reason": "prompt_exceeds_max_length", "full_len": full_len}

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def make_supervised_seq2seq_collator(tok, ignore_index: int = -100):
    from transformers import DataCollatorForSeq2Seq

    base = DataCollatorForSeq2Seq(tokenizer=tok, padding=True, label_pad_token_id=ignore_index)

    def collate(features):
        batch = base(features)
        assert_supervised_labels(batch["labels"], min_supervised=1, ignore_index=ignore_index, context="SFT batch")
        return batch

    return collate


def prepare_sft_dataset(rows: list[dict], tok, max_length: int):
    """Build SFT dataset with exact token-length checks and guaranteed assistant supervision."""
    from datasets import Dataset

    if not rows:
        raise ValueError("SFT dataset is empty.")

    encoded: list[dict] = []
    dropped_too_long = 0
    fallback = False
    for r in rows:
        item = encode_sft_messages(r["messages"], tok, max_length)
        if item is None:
            fallback = True
            break
        if "dropped_reason" in item:
            dropped_too_long += 1
            continue
        assert_supervised_labels(item["labels"], min_supervised=1, context="prepare_sft_dataset")
        encoded.append(item)

    if not fallback:
        if dropped_too_long:
            LOG.warning("Dropped %d/%d SFT examples exceeding max_length=%d before assistant tokens.",
                        dropped_too_long, len(rows), max_length)
        if not encoded:
            raise ValueError(f"All {len(rows)} SFT examples were dropped as longer than max_length={max_length}.")
        LOG.info("SFT assistant-only masking via exact offsets (%d examples, max_length=%d).", len(encoded), max_length)
        return Dataset.from_list(encoded), make_supervised_seq2seq_collator(tok)

    texts = [tok.apply_chat_template(r["messages"], tokenize=False) for r in rows]
    template = detect_response_template(texts[0]) if texts else None
    if template:
        has_multi_turn = any(sum(1 for m in r["messages"] if m.get("role") == "assistant") > 1 for r in rows)
        instr = INSTRUCTION_TEMPLATES.get(template) if has_multi_turn else None
        resp_ids = tok.encode(template, add_special_tokens=False)
        instr_ids = tok.encode(instr, add_special_tokens=False) if instr else None
        collator = make_strict_completion_collator(resp_ids, tok, instruction_template=instr_ids)
        kept: list[str] = []
        for txt in texts:
            enc = tok(txt, add_special_tokens=False, truncation=True, max_length=max_length)
            try:
                collator([{"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}])
            except ValueError:
                dropped_too_long += 1
                continue
            kept.append(txt)
        if dropped_too_long:
            LOG.warning("Dropped %d/%d SFT examples that lacked supervised tokens after max_length=%d truncation.",
                        dropped_too_long, len(rows), max_length)
        if not kept:
            raise ValueError(f"All {len(rows)} SFT examples failed assistant-template supervision check.")
        LOG.info("Loss on assistant tokens only via StrictDataCollatorForCompletionOnlyLM (template %r)", template)
        return Dataset.from_dict({"text": kept}), collator

    LOG.warning("Unknown chat template; training on full sequences with supervised-token guard.")
    from transformers import DataCollatorForLanguageModeling

    base_collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

    def guarded_full_collator(features):
        batch = base_collator(features)
        assert_supervised_labels(batch["labels"], min_supervised=1, context="full-sequence SFT")
        return batch

    kept = [t for t in texts if len(tok(t, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]) >= 2]
    if not kept:
        raise ValueError("All SFT examples had < 2 tokens.")
    return Dataset.from_dict({"text": kept}), guarded_full_collator


def get_fixed_sft_trainer_cls():
    """Return an SFTTrainer subclass enforcing exact global shifted-token loss normalization."""
    global _FIXED_SFT_TRAINER_CLS
    if _FIXED_SFT_TRAINER_CLS is not None:
        return _FIXED_SFT_TRAINER_CLS

    import torch
    from transformers.loss.loss_utils import ForCausalLMLoss
    from trl import SFTTrainer

    class FixedSFTTrainer(SFTTrainer):
        """SFTTrainer with guaranteed global shifted-token normalization across accumulation windows."""

        def get_batch_samples(self, epoch_iterator, num_batches):
            batch_samples = []
            for _ in range(num_batches):
                try:
                    batch_samples.append(next(epoch_iterator))
                except StopIteration:
                    break
            if not batch_samples or "labels" not in batch_samples[0]:
                return batch_samples, None
            num_items = sum(int(b["labels"][..., 1:].ne(-100).sum().item()) for b in batch_samples)
            if self.accelerator.num_processes > 1 and getattr(self.args, "average_tokens_across_devices", False):
                t = torch.tensor(num_items, device=self.args.device, dtype=torch.long)
                num_items = int(self.accelerator.gather(t).sum().item())
            return batch_samples, num_items

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if "labels" in inputs:
                assert_supervised_labels(inputs["labels"], min_supervised=1, context="FixedSFTTrainer.compute_loss")
            if (
                self.model_accepts_loss_kwargs
                and num_items_in_batch is not None
                and self.compute_loss_func is None
                and self.label_smoother is None
            ):
                return super().compute_loss(
                    model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
                )

            labels = inputs.get("labels")
            if labels is None:
                return super().compute_loss(
                    model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
                )

            model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
            outputs = model(**model_inputs)
            logits = outputs["logits"] if isinstance(outputs, dict) else outputs[0]
            vocab_size = logits.shape[-1]
            loss = ForCausalLMLoss(logits, labels, vocab_size=vocab_size, num_items_in_batch=num_items_in_batch)
            if num_items_in_batch is None:
                loss = loss / max(1, int(self.args.gradient_accumulation_steps))
            elif self.accelerator.num_processes > 1 and getattr(self.args, "average_tokens_across_devices", False):
                loss = loss * self.accelerator.num_processes
            return (loss, outputs) if return_outputs else loss

    _FIXED_SFT_TRAINER_CLS = FixedSFTTrainer
    return _FIXED_SFT_TRAINER_CLS


def filter_dpo_rows_by_token_length(rows: list[dict], tok, max_prompt_length: int, max_length: int) -> tuple[list[dict], int]:
    """Filter DPO rows using exact tokenized prompt lengths instead of char/3.5 heuristics."""
    kept: list[dict] = []
    dropped = 0
    prompt_cap = min(max_prompt_length, max(0, max_length - 2))
    for r in rows:
        prompt = r["prompt"]
        if isinstance(prompt, list):
            prompt_text = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        else:
            prompt_text = str(prompt)
        prompt_len = len(tok(prompt_text, add_special_tokens=False)["input_ids"])
        if prompt_len > prompt_cap:
            dropped += 1
            continue
        kept.append(r)
    if dropped:
        LOG.warning("Dropped %d/%d DPO pairs whose tokenized prompt exceeded limit (%d tokens).",
                    dropped, len(rows), prompt_cap)
    if not kept:
        raise ValueError(f"All {len(rows)} DPO pairs exceeded prompt length limit ({prompt_cap} tokens).")
    return kept, dropped


def run_sft(cfg: dict) -> Path:
    if cfg.get("smoke"):
        return _mock(cfg, "sft_adapter")
    from transformers import AutoModelForCausalLM
    from trl import SFTConfig

    base = get(cfg, "models.base")
    tc = get(cfg, "training.sft", {})
    tok = _tokenizer(base)
    rows = read_jsonl(out_path(cfg, "data", "sft.jsonl"))
    max_seq_len = int(tc.get("max_length", 2048))
    train_ds, collator = prepare_sft_dataset(rows, tok, max_seq_len)
    dtype, bf16, fp16 = _precision(cfg)
    FixedSFTTrainer = get_fixed_sft_trainer_cls()

    def build_and_train(bs: int, accum: int):
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)
        _resize_embeddings_if_needed(model, tok)
        args = SFTConfig(
            output_dir=str(model_dir(cfg, "sft_run")), num_train_epochs=float(tc.get("epochs", 1)),
            per_device_train_batch_size=bs, gradient_accumulation_steps=accum,
            learning_rate=float(tc.get("lr", 2e-4)), lr_scheduler_type="cosine", warmup_ratio=0.03, logging_steps=10,
            save_strategy="no", bf16=bf16, fp16=fp16, report_to="none", seed=int(cfg.get("seed", 42)),
            gradient_checkpointing=bool(get(cfg, "training.gradient_checkpointing", True)),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            max_seq_length=max_seq_len, dataset_text_field="text", packing=False,
            dataset_kwargs={"add_special_tokens": False}, remove_unused_columns=True)
        trainer = FixedSFTTrainer(model=model, args=args, train_dataset=train_ds, processing_class=tok,
                                  peft_config=_lora(cfg), data_collator=collator)
        result = trainer.train()
        _log_train_metrics(cfg, "sft", result, bs, accum, len(train_ds))
        return trainer

    trainer = fit_with_backoff(build_and_train, int(tc.get("batch_size", 4)), int(tc.get("grad_accum", 4)), what="SFT")
    out = model_dir(cfg, "sft_adapter")
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    LOG.info("Saved SFT adapter to %s", out)
    return out


def merge_sft(cfg: dict) -> Path:
    if cfg.get("smoke"):
        return _mock(cfg, "sft_merged")
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = get(cfg, "models.base")
    dtype, _, _ = _precision(cfg)
    tok = _tokenizer(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)
    _resize_embeddings_if_needed(model, tok)
    model = PeftModel.from_pretrained(model, str(model_dir(cfg, "sft_adapter"))).merge_and_unload()
    out = model_dir(cfg, "sft_merged")
    model.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
    LOG.info("Saved merged SFT model to %s", out)
    return out


def run_dpo(cfg: dict) -> Path:
    if cfg.get("smoke"):
        return _mock(cfg, "dpo_adapter")
    from datasets import Dataset
    from transformers import AutoModelForCausalLM
    from trl import DPOConfig, DPOTrainer
    from .dpo_fixed import FixedDPOTrainer

    start = model_dir(cfg, "sft_merged")
    if not (start / "config.json").exists():
        raise FileNotFoundError(f"{start} not found. Run `python -m injd.cli sft` and `merge` first.")
    tc = get(cfg, "training.dpo", {})
    impl = str(tc.get("impl", "fixed")).strip().lower()
    if impl not in ("fixed", "trl_legacy"):
        raise ValueError(f"Unknown training.dpo.impl {impl!r}; expected 'fixed' or 'trl_legacy'.")

    tok = _tokenizer(str(start))
    rows = read_jsonl(out_path(cfg, "data", "dpo.jsonl"))
    max_len = int(tc.get("max_length", 2048))
    max_prompt_len = int(tc.get("max_prompt_length", 1792))

    if impl == "trl_legacy":
        LOG.warning(
            "DPO running with training.dpo.impl='trl_legacy' (TRL 0.12.2 DPOTrainer): KNOWN BUGS — "
            "gradient accumulation scales gradients by gradient_accumulation_steps, concatenated_forward "
            "truncates the final valid token on padded microbatches, and conversational completions receive "
            "duplicate EOS tokens. Switch to training.dpo.impl='fixed'."
        )
        trainer_cls = DPOTrainer
    else:
        rows, _ = filter_dpo_rows_by_token_length(rows, tok, max_prompt_len, max_len)
        trainer_cls = FixedDPOTrainer

    ds = Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows])
    dtype, bf16, fp16 = _precision(cfg)

    def build_and_train(bs: int, accum: int):
        model = AutoModelForCausalLM.from_pretrained(str(start), torch_dtype=dtype)
        _resize_embeddings_if_needed(model, tok)
        args = DPOConfig(
            output_dir=str(model_dir(cfg, "dpo_run")), num_train_epochs=float(tc.get("epochs", 1)),
            per_device_train_batch_size=bs, gradient_accumulation_steps=accum,
            learning_rate=float(tc.get("lr", 5e-6)), beta=float(tc.get("beta", 0.1)), lr_scheduler_type="cosine",
            warmup_ratio=0.1, logging_steps=10, save_strategy="no", bf16=bf16, fp16=fp16, report_to="none",
            seed=int(cfg.get("seed", 42)), max_length=max_len,
            max_prompt_length=max_prompt_len,
            gradient_checkpointing=bool(get(cfg, "training.gradient_checkpointing", True)),
            gradient_checkpointing_kwargs={"use_reentrant": False}, remove_unused_columns=False)
        # ref_model=None with a PEFT config: TRL uses the adapter-disabled model (sft_merged) as the reference.
        trainer = trainer_cls(model=model, ref_model=None, args=args, train_dataset=ds, processing_class=tok,
                              peft_config=_lora(cfg))
        result = trainer.train()
        _log_train_metrics(cfg, "dpo", result, bs, accum, len(rows), trainer, extra={"dpo_impl": impl})
        return trainer

    trainer = fit_with_backoff(build_and_train, int(tc.get("batch_size", 2)), int(tc.get("grad_accum", 8)), what="DPO")
    out = model_dir(cfg, "dpo_adapter")
    trainer.save_model(str(out))
    LOG.info("Saved DPO adapter to %s", out)
    return out


def resolve(cfg: dict, variant: str) -> tuple[str, str | None]:
    """(model path, adapter path or None) for base / sft / dpo."""
    if variant == "base":
        return get(cfg, "models.base"), None
    merged, sft_adapter = model_dir(cfg, "sft_merged"), model_dir(cfg, "sft_adapter")
    if variant == "sft":
        if (merged / "config.json").exists() or (merged / "MOCK").exists():
            return str(merged), None
        return get(cfg, "models.base"), str(sft_adapter)
    if variant == "dpo":
        return str(merged), str(model_dir(cfg, "dpo_adapter"))
    raise ValueError(f"Unknown model variant {variant}")
