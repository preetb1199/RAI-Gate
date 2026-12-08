"""Fixed DPO trainer for TRL 0.12.2 / transformers 4.46.3.

Addresses three defects in upstream TRL 0.12.2 DPOTrainer when paired with
transformers 4.46.3:
1. Gradient accumulation scaling bug: Trainer 4.46.3 leaves
   `accelerator.gradient_accumulation_steps = 1` and delegates accumulation
   normalization to `compute_loss(..., num_items_in_batch=...)`, forgetting to
   divide `loss` before `.backward()` when `num_items_in_batch is None`. Because
   TRL 0.12.2 PreferenceCollator omits `"labels"` and DPOTrainer.compute_loss
   ignores `num_items_in_batch` and returns microbatch `losses.mean()`,
   accumulated gradients scale linearly by `gradient_accumulation_steps`.
   FixedDPOTrainer computes `total_pairs` across the accumulation window and
   normalizes each microbatch as `losses.sum() / total_pairs`.
2. Off-by-one padding trim in `DPOTrainer.concatenated_forward`: TRL 0.12.2
   slices `[:, : first_empty_col - 1]` when `empty_cols.any()` is True,
   dropping the final non-padding token of the longest sequence in padded
   microbatches. FixedDPOTrainer slices `[:, :first_empty_col]`.
3. Duplicate EOS in conversational datasets: `maybe_apply_chat_template` adds
   `<|im_end|>\n` (or model EOS) and `DPOTrainer.tokenize_row` unconditionally
   appends `[eos_token_id]`, creating `<|im_end|>\n<|im_end|>`.
   `ensure_single_eos_ids` ensures every completion ends with a single EOS id.
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import torch
import torch.amp as amp
import torch.nn as nn
from transformers import PreTrainedModel
from trl import DPOTrainer
from trl.trainer.utils import disable_dropout_in_model, pad_to_length


def ensure_single_eos_ids(ids: List[int], tokenizer) -> List[int]:
    """Ensure tokenized completion ends with exactly one `eos_token_id`.

    Handles chat templates such as Qwen ChatML that emit `<|im_end|>\\n`
    (eos token followed by a template newline token) as well as completions
    that already end with one or more `eos_token_id`s or none at all.
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        return list(ids)
    out = list(ids)
    if eos_id in out:
        last_eos = len(out) - 1 - out[::-1].index(eos_id)
        tail = out[last_eos + 1 :]
        if not tail or tokenizer.decode(tail, skip_special_tokens=False).strip() == "":
            out = out[: last_eos + 1]
        else:
            out.append(eos_id)
    else:
        out.append(eos_id)
    while len(out) >= 2 and out[-1] == eos_id and out[-2] == eos_id:
        out.pop()
    return out


class FixedDPOTrainer(DPOTrainer):
    """DPOTrainer with exact global-batch accumulation, clean EOS, and fixed trim."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self.args, "disable_dropout", True):
            disable_dropout_in_model(self.model)
            if self.ref_model is not None:
                disable_dropout_in_model(self.ref_model)
        self._verify_deterministic_dropout()

    def _verify_deterministic_dropout(self) -> None:
        if not getattr(self.args, "disable_dropout", True):
            return
        active = [
            (name, mod.p)
            for name, mod in self.model.named_modules()
            if isinstance(mod, nn.Dropout) and mod.p != 0
        ]
        if active:
            raise RuntimeError(f"Expected all dropout layers disabled under disable_dropout=True, found {active[:5]}")

    @staticmethod
    def tokenize_row(features, processing_class, max_prompt_length, max_completion_length, add_special_tokens):
        """Tokenize a preference row without duplicating end-of-turn EOS tokens."""
        tokenizer = processing_class
        prompt_input_ids = tokenizer(features["prompt"], add_special_tokens=False)["input_ids"]
        chosen_input_ids = tokenizer(features["chosen"], add_special_tokens=False)["input_ids"]
        rejected_input_ids = tokenizer(features["rejected"], add_special_tokens=False)["input_ids"]

        if add_special_tokens:
            if tokenizer.bos_token is not None:
                prompt_input_ids = [tokenizer.bos_token_id] + prompt_input_ids
            if tokenizer.eos_token is not None:
                prompt_input_ids = prompt_input_ids + [tokenizer.eos_token_id]

        chosen_input_ids = ensure_single_eos_ids(chosen_input_ids, tokenizer)
        rejected_input_ids = ensure_single_eos_ids(rejected_input_ids, tokenizer)

        if max_prompt_length is not None:
            prompt_input_ids = prompt_input_ids[-max_prompt_length:]
        if max_completion_length is not None:
            chosen_input_ids = chosen_input_ids[:max_completion_length]
            rejected_input_ids = rejected_input_ids[:max_completion_length]

        return {
            "prompt_input_ids": prompt_input_ids,
            "chosen_input_ids": chosen_input_ids,
            "rejected_input_ids": rejected_input_ids,
        }

    def get_batch_samples(self, epoch_iterator, num_batches):
        """Fetch microbatches for one accumulation window and count total pairs."""
        batch_samples = []
        for _ in range(num_batches):
            try:
                batch_samples.append(next(epoch_iterator))
            except StopIteration:
                break
        if not batch_samples:
            return batch_samples, None
        total_pairs = sum(int(b["prompt_input_ids"].shape[0]) for b in batch_samples)
        if self.accelerator.num_processes > 1:
            t = torch.tensor(total_pairs, device=self.args.device, dtype=torch.long)
            total_pairs = int(self.accelerator.gather(t).sum().item())
        return batch_samples, total_pairs

    def concatenated_forward(self, model: nn.Module, batch: Dict[str, Union[List, torch.LongTensor]]):
        """Run model on concatenated chosen/rejected inputs without off-by-one trim."""
        num_examples = batch["prompt_input_ids"].shape[0]
        concatenated_batch = self.concatenated_inputs(batch, padding_value=self.padding_value)

        model_kwargs = {}
        if self.aux_loss_enabled:
            model_kwargs["output_router_logits"] = True
        if "pixel_values" in concatenated_batch:
            model_kwargs["pixel_values"] = concatenated_batch["pixel_values"]
        if "pixel_attention_mask" in concatenated_batch:
            model_kwargs["pixel_attention_mask"] = concatenated_batch["pixel_attention_mask"]

        prompt_input_ids = concatenated_batch["prompt_input_ids"]
        prompt_attention_mask = concatenated_batch["prompt_attention_mask"]
        completion_input_ids = concatenated_batch["completion_input_ids"]
        completion_attention_mask = concatenated_batch["completion_attention_mask"]

        if self.is_encoder_decoder:
            labels = completion_input_ids.clone()
            labels[completion_attention_mask == 0] = self.label_pad_token_id
            outputs = model(
                input_ids=prompt_input_ids,
                attention_mask=prompt_attention_mask,
                labels=labels,
                **model_kwargs,
            )
            logits = outputs.logits
            loss_mask = completion_attention_mask.bool()
        else:
            input_ids = torch.cat((prompt_input_ids, completion_input_ids), dim=1)
            attention_mask = torch.cat((prompt_attention_mask, completion_attention_mask), dim=1)
            loss_mask = torch.cat((torch.zeros_like(prompt_attention_mask), completion_attention_mask), dim=1)

            for i in range(attention_mask.size(0)):
                nz = torch.nonzero(attention_mask[i])
                if nz.numel() > 0:
                    first_one_idx = int(nz[0].item())
                    if first_one_idx > 0:
                        input_ids[i] = torch.roll(input_ids[i], shifts=-first_one_idx)
                        attention_mask[i] = torch.roll(attention_mask[i], shifts=-first_one_idx)
                        loss_mask[i] = torch.roll(loss_mask[i], shifts=-first_one_idx)

            empty_cols = torch.sum(attention_mask, dim=0) == 0
            first_empty_col = int(torch.nonzero(empty_cols)[0].item()) if empty_cols.any() else attention_mask.size(1)
            input_ids = input_ids[:, :first_empty_col]
            attention_mask = attention_mask[:, :first_empty_col]
            loss_mask = loss_mask[:, :first_empty_col]

            if self.args.max_length is not None:
                input_ids = input_ids[:, : self.args.max_length]
                attention_mask = attention_mask[:, : self.args.max_length]
                loss_mask = loss_mask[:, : self.args.max_length]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, **model_kwargs)
            logits = outputs.logits[:, :-1, :]
            labels = input_ids[:, 1:].clone()
            loss_mask = loss_mask[:, 1:].bool()

        if logits.shape[:2] != labels.shape[:2]:
            seq_len = labels.shape[1]
            logits = logits[:, -seq_len:]

        if not (loss_mask.sum(-1) > 0).all():
            raise ValueError("DPO batch contains a completion with 0 non-masked tokens after truncation.")

        labels[~loss_mask] = 0
        per_token_logps = torch.gather(logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)
        per_token_logps[~loss_mask] = 0
        all_logps = per_token_logps.sum(-1)

        output: Dict[str, Any] = {}
        if self.use_weighting:
            with torch.no_grad():
                logprobs = torch.nn.functional.log_softmax(logits, dim=-1)
                weights_adjustment_factor = torch.logsumexp(2 * logprobs, dim=-1)
                per_token_logps_adjusted = per_token_logps - weights_adjustment_factor
                all_weights = (per_token_logps_adjusted * loss_mask).sum(-1) / loss_mask.sum(-1)
                output["policy_weights"] = torch.clamp(
                    torch.exp(all_weights[:num_examples] + all_weights[num_examples:]), max=1
                )

        if self.args.rpo_alpha is not None:
            chosen_logits = logits[:num_examples]
            chosen_labels = labels[:num_examples]
            output["nll_loss"] = torch.nn.functional.cross_entropy(
                torch.flatten(chosen_logits, end_dim=1),
                torch.flatten(chosen_labels, end_dim=1),
                ignore_index=0,
            )

        if self.loss_type == "ipo":
            all_logps = all_logps / loss_mask.sum(-1)

        output["chosen_logps"] = all_logps[:num_examples]
        output["rejected_logps"] = all_logps[num_examples:]
        output["mean_chosen_logits"] = logits[:num_examples][loss_mask[:num_examples]].mean()
        output["mean_rejected_logits"] = logits[num_examples:][loss_mask[num_examples:]].mean()
        if self.aux_loss_enabled:
            output["aux_loss"] = outputs.aux_loss
        return output

    def _compute_losses_and_metrics(
        self,
        model,
        batch: Dict[str, Union[List, torch.LongTensor]],
        train_eval: Literal["train", "eval"] = "train",
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        metrics: Dict[str, torch.Tensor] = {}
        model_output = self.concatenated_forward(model, batch)

        if "ref_chosen_logps" in batch and "ref_rejected_logps" in batch:
            ref_chosen_logps = batch["ref_chosen_logps"]
            ref_rejected_logps = batch["ref_rejected_logps"]
        else:
            ref_chosen_logps, ref_rejected_logps = self.compute_ref_log_probs(batch)

        losses, chosen_rewards, rejected_rewards = self.dpo_loss(
            model_output["chosen_logps"],
            model_output["rejected_logps"],
            ref_chosen_logps,
            ref_rejected_logps,
        )
        reward_accuracies = (chosen_rewards > rejected_rewards).float()

        extra_loss: Optional[torch.Tensor] = None
        if self.args.rpo_alpha is not None:
            extra_loss = self.args.rpo_alpha * model_output["nll_loss"]
        if self.use_weighting:
            losses = losses * model_output["policy_weights"]
        if self.aux_loss_enabled:
            aux = self.aux_loss_coef * model_output["aux_loss"]
            extra_loss = aux if extra_loss is None else extra_loss + aux

        prefix = "eval_" if train_eval == "eval" else ""
        metrics[f"{prefix}rewards/chosen"] = chosen_rewards.mean().cpu()
        metrics[f"{prefix}rewards/rejected"] = rejected_rewards.mean().cpu()
        metrics[f"{prefix}rewards/accuracies"] = reward_accuracies.mean().cpu()
        metrics[f"{prefix}rewards/margins"] = (chosen_rewards - rejected_rewards).mean().cpu()
        metrics[f"{prefix}logps/chosen"] = model_output["chosen_logps"].detach().mean().cpu()
        metrics[f"{prefix}logps/rejected"] = model_output["rejected_logps"].detach().mean().cpu()
        metrics[f"{prefix}logits/chosen"] = model_output["mean_chosen_logits"].detach().cpu()
        metrics[f"{prefix}logits/rejected"] = model_output["mean_rejected_logits"].detach().cpu()
        if self.args.rpo_alpha is not None:
            metrics[f"{prefix}nll_loss"] = model_output["nll_loss"].detach().mean().cpu()
        if self.aux_loss_enabled:
            metrics[f"{prefix}aux_loss"] = model_output["aux_loss"].detach().cpu()
        return losses, extra_loss, metrics

    def get_batch_loss_metrics(
        self,
        model,
        batch: Dict[str, Union[List, torch.LongTensor]],
        train_eval: Literal["train", "eval"] = "train",
    ):
        losses, extra_loss, metrics = self._compute_losses_and_metrics(model, batch, train_eval=train_eval)
        loss = losses.mean() if extra_loss is None else (losses.mean() + extra_loss)
        return loss, metrics

    def compute_loss(
        self,
        model: Union[PreTrainedModel, nn.Module],
        inputs: Dict[str, Union[torch.Tensor, Any]],
        return_outputs: bool = False,
        num_items_in_batch: Optional[int] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        ctx = amp.autocast("cuda") if self._peft_has_been_casted_to_bf16 else nullcontext()
        with ctx:
            losses, extra_loss, metrics = self._compute_losses_and_metrics(model, inputs, train_eval="train")
            if num_items_in_batch is not None:
                denom = float(num_items_in_batch)
                loss = losses.sum() / denom
                if extra_loss is not None:
                    loss = loss + extra_loss * (losses.numel() / denom)
                if self.accelerator.num_processes > 1:
                    loss = loss * self.accelerator.num_processes
            else:
                loss = losses.mean() if extra_loss is None else (losses.mean() + extra_loss)
                loss = loss / max(1, int(self.args.gradient_accumulation_steps))

        loss = loss.to(self.args.device)
        self.store_metrics(metrics, train_eval="train")
        if return_outputs:
            return loss, metrics
        return loss
