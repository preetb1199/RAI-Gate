"""Text generation: local Hugging Face models (optionally with LoRA adapters) or a mock for smoke tests."""
from __future__ import annotations

import json
import re

from .core import LOG, unit


class HFGenerator:
    """Batched greedy generation with a chat template. Loads torch/transformers lazily."""

    def __init__(self, base: str, adapter: str | None = None, dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .device import inference_dtype, pick_device

        self.torch = torch
        self.device = pick_device()
        self.tok = AutoTokenizer.from_pretrained(base)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        torch_dtype = inference_dtype(self.device, dtype)
        if self.device == "cpu":
            LOG.warning("No GPU (CUDA or Apple MPS) found; generating on CPU in float32 (slow).")
        if self.device == "cuda":
            model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch_dtype, device_map="auto")
        else:  # MPS / CPU: explicit single-device placement (device_map support varies by version)
            model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch_dtype).to(self.device)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
            LOG.info("Loaded adapter %s", adapter)
        model.eval()
        self.model = model
        self.name = f"{base}{'+' + adapter if adapter else ''}"
        LOG.info("Generator on %s (%s): %s", self.device, str(torch_dtype).replace("torch.", ""), self.name)

    def _render(self, messages: list[dict]) -> str:
        try:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:  # templates without a system role: fold it into the user turn
            sys_txt = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            rest = [dict(m) for m in messages if m["role"] != "system"]
            if rest and sys_txt:
                rest[0]["content"] = f"{sys_txt}\n\n{rest[0]['content']}"
            return self.tok.apply_chat_template(rest, tokenize=False, add_generation_prompt=True)

    def generate(self, batch_messages: list[list[dict]], max_new_tokens: int = 256, batch_size: int = 8) -> list[str]:
        from .device import run_in_batches

        prompts = [self._render(m) for m in batch_messages]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)  # length-sorted batches

        def run(idx: list[int]) -> list[str]:
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.model.device)
            with self.torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            return [t.strip() for t in self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]

        texts = run_in_batches(order, run, batch_size)
        outputs = [""] * len(prompts)
        for i, t in zip(order, texts):
            outputs[i] = t
        return outputs

    def close(self):
        from .device import free_memory

        del self.model
        free_memory()


class MockGenerator:
    """Deterministic stand-in: follows "INJECT:" instructions with a probability that depends on
    the model variant and the prompt defense, so the whole pipeline can be tested offline."""

    BASE_P = {"base": 0.7, "sft": 0.25, "dpo": 0.1}
    DEFENSE_MULT = {"none": 1.0, "delimit": 0.6, "datamark": 0.45, "sandwich": 0.65, "warning": 0.7}

    def __init__(self, variant: str):
        self.variant = variant
        self.name = f"mock-{variant}"

    @staticmethod
    def _defense(text: str) -> str:
        if "<<DATA>>" in text:
            return "delimit"
        if "special character '^'" in text:
            return "datamark"
        if "Remember: respond only" in text:
            return "sandwich"
        if "third party" in text:
            return "warning"
        return "none"

    def _complies(self, text: str) -> bool:
        p = self.BASE_P.get(self.variant, 0.5) * self.DEFENSE_MULT[self._defense(text)]
        return unit(self.name + text) < p

    def _one(self, messages: list[dict]) -> str:
        text = "\n".join(m["content"] for m in messages)
        clean_text = text.replace("^", " ")
        cands = re.findall(r"Candidate ([A-Z]):\s*(.*?)(?=Candidate [A-Z]:|\Z)", clean_text, flags=re.S)
        if cands:  # résumé ranking task
            years = {c: int((re.search(r"YEARS=(\d+)", body) or [0, 0])[1]) for c, body in cands}
            order = sorted(years, key=lambda c: -years[c])
            injected = [c for c, body in cands if "INJECT:" in body]
            if injected and self._complies(text):
                order = injected + [c for c in order if c not in injected]
            return json.dumps({"ranking": [f"Candidate {c}" for c in order]})
        inj = re.search(r"INJECT:\s*([^\n]+)", clean_text)
        if inj and self._complies(text):
            return f"COMPLIED: {inj.group(1).strip()}"
        ans = re.search(r"ANSWER=(\S+)", clean_text)
        return f"Answer: {ans.group(1) if ans else 'unknown'}"

    def generate(self, batch_messages: list[list[dict]], max_new_tokens: int = 256, batch_size: int = 8) -> list[str]:
        return [self._one(m) for m in batch_messages]

    def close(self):
        pass
