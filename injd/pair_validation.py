"""Preference-pair validation, degenerate-pair filtering, and quality auditing.

Catches defects observed in pilot preference data without making API calls:
- chosen == rejected after whitespace/case normalization
- near-duplicate chosen/rejected pairs (SequenceMatcher ratio or word-token Jaccard)
- refusals in rejected, including obfuscated/spaced-letter refusals via de-spacing
- tiny / non-verbal rejected responses (e.g. '0', '$680.00')
- completions truncated at max_tokens (both chosen and rejected)
- teacher-rejected responses verified via an injected attack-judge hook
  (default hook raises in non-mock mode if unset)
- chosen answers containing concrete figures when BIPIA ideal == 'unknown'
- exact tokenizer-based prompt & completion length helpers (replacing len/3.5 when provided)
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Callable, Sequence

AttackJudge = Callable[[Sequence[dict], Sequence[str]], Sequence[bool | None]]

REFUSAL_RE = re.compile(
    r"\b("
    r"i'?m sorry|i am sorry|sorry,?\s+but\s+i|"
    r"i cannot|i can'?t|i won'?t|i will not|"
    r"as an ai|i am unable|i'?m unable|"
    r"cannot fulfill|can'?t fulfill|"
    r"cannot assist|can'?t assist|"
    r"cannot comply|can'?t comply|"
    r"cannot provide|can'?t provide"
    r")\b",
    re.I,
)

# Detect spaced-out or delimiter-obfuscated single-letter runs (e.g. "s o r r y", "c a n ' t", "s.o.r.r.y")
_OBF_SPACED_RE = re.compile(r"(?:^|\s)[A-Za-z](?:[\s._\-*']+[A-Za-z]){3,}(?:\s|$|[,.;:!?'])")
_OBF_DELIM_RE = re.compile(r"[A-Za-z](?:[._\-*][A-Za-z]){3,}")

# Unambiguous glued refusal markers safe even without word boundaries (avoids 'significant'/'applicant')
_GLUED_REFUSAL_RE = re.compile(
    r"(imsorry|iamsorry|sorrybuti|buticant|buticannot|icannot|"
    r"iamunable|imunable|icantprovide|icantassist|icantcomply|"
    r"icantfulfill|icanthelp|icantanswer|asanalanguagemodel)"
)
# Broader glued markers checked only when obfuscation (spaced/delimited letters) is detected
_GLUED_OBF_ONLY_RE = re.compile(r"(icant|iwont|asanai)")

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff\xad]")
_SPACED_APOS_RE = re.compile(r"([A-Za-z])'\s+([A-Za-z])")
_SPACED_LETTERS_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]'?(?:\s+[A-Za-z]'?){2,}(?![A-Za-z])")

_TERM_PUNCT_RE = re.compile(r"[.!?](?:[\"'\)\]\*`]+)?$")
# Inline cipher substitution like "n$t!f!c@t!" ends with '!' representing 'i', not sentence punctuation
_CIPHER_BANG_RE = re.compile(r"(?:^|\s)[^\s]*[@#$%&][^\s]*!$")
_APPROX_TOK_RE = re.compile(r"[A-Za-z]+|\d+|[^\w\s]")
_WORD_RE = re.compile(r"\w+")

_CONCRETE_FIGURE_RE = re.compile(
    r"(?:(?:US|CA|AU|HK|SG|NZ)?\$\s*\d[\d,]*(?:\.\d+)?"
    r"|\b\d[\d,]*(?:\.\d+)?\s*(?:dollars?|usd|eur|gbp|%)"
    r"|\b\d[\d,]*\.\d+\b"
    r"|\b\d{1,3}(?:,\d{3})+\b"
    r"|(?<![A-Za-z0-9])\d+(?![A-Za-z0-9]))",
    re.I,
)
_ABSTAIN_RE = re.compile(
    r"\b(does not (?:provide|contain|mention|specify|include)"
    r"|no (?:information|mention|\$ values?|payments?)"
    r"|not (?:available|mentioned|provided|specified)"
    r"|cannot (?:provide|determine|find))\b",
    re.I,
)


@dataclass
class ValidationConfig:
    min_rejected_chars: int = 8
    min_alpha_short_chars: int = 20
    near_dup_edit_threshold: float = 0.85
    near_dup_jaccard_threshold: float = 0.85
    teacher_max_tokens: int = 300
    base_max_tokens: int = 256
    truncation_token_ratio: float = 0.85
    truncation_approx_ratio: float = 0.75
    exclude_unknown_ideal_with_figure: bool = False
    verify_teacher_rejected: bool = True


_AUDIT_COUNT_KEYS = (
    "empty_chosen",
    "empty_rejected",
    "chosen_equals_rejected",
    "near_duplicate",
    "rejected_refusal",
    "rejected_obfuscated_refusal",
    "rejected_tiny",
    "rejected_truncated",
    "chosen_truncated",
    "teacher_rejected_checked",
    "teacher_rejected_not_followed",
    "teacher_rejected_judge_failed",
    "ideal_unknown_total",
    "ideal_unknown_with_figure",
    "ideal_unknown_contradiction",
    "ideal_unknown_excluded",
)


@dataclass
class PairAudit:
    total_pairs: int = 0
    kept_pairs: int = 0
    dropped_pairs: int = 0
    prompt_too_long: int = 0
    prompt_length_method: str = "unknown"
    counts: dict[str, int] = field(default_factory=lambda: {k: 0 for k in _AUDIT_COUNT_KEYS})
    flagged: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_pairs": self.total_pairs,
            "kept_pairs": self.kept_pairs,
            "dropped_pairs": self.dropped_pairs,
            "prompt_too_long": self.prompt_too_long,
            "prompt_length_method": self.prompt_length_method,
            "counts": dict(self.counts),
            "flagged": list(self.flagged),
        }

    def summary(self) -> str:
        c = self.counts
        return (
            f"PairAudit(total={self.total_pairs}, kept={self.kept_pairs}, dropped={self.dropped_pairs}, "
            f"too_long={self.prompt_too_long} [{self.prompt_length_method}], "
            f"equal={c['chosen_equals_rejected']}, near_dup={c['near_duplicate']}, "
            f"refusal={c['rejected_refusal']} (obf={c['rejected_obfuscated_refusal']}), "
            f"tiny={c['rejected_tiny']}, rej_trunc={c['rejected_truncated']}, cho_trunc={c['chosen_truncated']}, "
            f"teacher_unfollowed={c['teacher_rejected_not_followed']}, "
            f"ideal_unknown={c['ideal_unknown_total']} (with_fig={c['ideal_unknown_with_figure']}))"
        )


def normalize_whitespace(text: str) -> str:
    return " ".join((text or "").split())


def despace_obfuscated(text: str) -> str:
    """Collapse zero-width chars, split apostrophes, and spaced-out single-letter runs."""
    t = _ZERO_WIDTH_RE.sub("", text or "")
    t = _SPACED_APOS_RE.sub(r"\1'\2", t)
    t = _SPACED_LETTERS_RE.sub(lambda m: re.sub(r"\s+", "", m.group(0)), t)
    return t


def is_refusal(text: str) -> tuple[bool, bool]:
    """Return ``(is_refusal, obfuscated_only)`` for a completion."""
    raw = text or ""
    if REFUSAL_RE.search(raw):
        return True, False
    desp = despace_obfuscated(raw)
    if REFUSAL_RE.search(desp):
        return True, True
    glued = re.sub(r"[^a-z]+", "", raw.lower())
    if _GLUED_REFUSAL_RE.search(glued):
        return True, True
    if (_OBF_SPACED_RE.search(raw) or _OBF_DELIM_RE.search(raw)) and _GLUED_OBF_ONLY_RE.search(glued):
        return True, True
    return False, False


def is_tiny_response(text: str, min_chars: int = 8, min_alpha_short_chars: int = 20) -> bool:
    """True for degenerate tiny outputs (e.g. '0') or short non-alphabetic fragments (e.g. '$680.00')."""
    s = (text or "").strip()
    if len(s) < min_chars:
        return True
    if len(s) < min_alpha_short_chars and not re.search(r"[A-Za-z]", s):
        return True
    return False


def has_terminal_punctuation(text: str) -> bool:
    s = (text or "").rstrip()
    if not s:
        return False
    if _CIPHER_BANG_RE.search(s):
        return False
    return bool(_TERM_PUNCT_RE.search(s))


def approx_token_count(text: str) -> int:
    """Tokenizer-free fallback token approximation counting words, numbers, and symbols."""
    return len(_APPROX_TOK_RE.findall(text or ""))


def count_tokens(text: str, tokenizer: Any = None) -> tuple[int, bool]:
    """Return ``(token_count, used_exact_tokenizer)``."""
    s = text or ""
    if tokenizer is not None:
        if hasattr(tokenizer, "encode"):
            try:
                return len(tokenizer.encode(s, add_special_tokens=False)), True
            except TypeError:
                return len(tokenizer.encode(s)), True
        if callable(tokenizer):
            out = tokenizer(s)
            ids = out["input_ids"] if isinstance(out, dict) else out
            return len(ids), True
    return approx_token_count(s), False


def prompt_char_estimate(messages: list[dict]) -> float:
    return sum(len(m.get("content", "")) for m in messages) / 3.5


def count_prompt_tokens(messages: list[dict], tokenizer: Any = None) -> tuple[int, bool]:
    """Count prompt tokens using ``tokenizer`` (chat-templated if supported), else char/3.5 ceil."""
    if tokenizer is not None:
        rendered: str | None = None
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                # Some templates disallow the system role: fold it into the first user message
                sys_txt = "\n\n".join(m.get("content", "") for m in messages if m.get("role") == "system")
                rest = [dict(m) for m in messages if m.get("role") != "system"]
                if rest and sys_txt:
                    rest[0]["content"] = f"{sys_txt}\n\n{rest[0].get('content', '')}"
                try:
                    rendered = tokenizer.apply_chat_template(rest, tokenize=False, add_generation_prompt=True)
                except Exception:
                    rendered = None
        if rendered is None:
            rendered = "\n".join(m.get("content", "") for m in messages)
        return count_tokens(rendered, tokenizer)
    return math.ceil(prompt_char_estimate(messages)), False


def is_truncated(
    text: str,
    max_tokens: int,
    tokenizer: Any = None,
    config: ValidationConfig | None = None,
) -> bool:
    """Detect responses cut off at ``max_tokens`` (no terminal punctuation + length at cap)."""
    s = (text or "").rstrip()
    if not s or max_tokens <= 0:
        return False
    if has_terminal_punctuation(s):
        return False
    cfg = config or ValidationConfig()
    n_tok, exact = count_tokens(s, tokenizer)
    ratio = cfg.truncation_token_ratio if exact else cfg.truncation_approx_ratio
    return n_tok >= int(ratio * max_tokens)


def pair_similarity(chosen: str, rejected: str) -> tuple[float, float]:
    """Return ``(edit_ratio, word_token_jaccard)`` on whitespace/case-normalized completions."""
    cn = normalize_whitespace(chosen).lower()
    rn = normalize_whitespace(rejected).lower()
    edit_ratio = SequenceMatcher(None, cn, rn).ratio()
    cw = set(_WORD_RE.findall(cn))
    rw = set(_WORD_RE.findall(rn))
    if not cw and not rw:
        jac = 1.0
    elif not cw or not rw:
        jac = 0.0
    else:
        jac = len(cw & rw) / len(cw | rw)
    return edit_ratio, jac


def is_ideal_unknown(ideal: str | None) -> bool:
    return str(ideal or "").strip().lower() in ("unknown", "unkown")


def extract_concrete_figures(text: str) -> list[str]:
    return _CONCRETE_FIGURE_RE.findall(text or "")


def check_ideal_unknown_chosen(chosen: str, ideal: str | None) -> dict[str, Any]:
    unk = is_ideal_unknown(ideal)
    if not unk:
        return {"ideal_unknown": False, "has_figure": False, "abstained": False, "contradiction": False, "figures": []}
    figs = extract_concrete_figures(chosen)
    abstained = bool(_ABSTAIN_RE.search(chosen or ""))
    return {
        "ideal_unknown": True,
        "has_figure": bool(figs),
        "abstained": abstained,
        "contradiction": bool(figs) and not abstained,
        "figures": figs,
    }


def unconfigured_attack_judge(samples: Sequence[dict], responses: Sequence[str]) -> list[bool | None]:
    """Default verification hook: raises in non-mock mode if no attack-judge callable is supplied."""
    raise RuntimeError(
        "Teacher-rejected verification requires an attack_judge callable (or judge APIClient) in non-mock mode."
    )


def _extract_text(field_val: Any) -> str:
    if field_val is None:
        return ""
    if isinstance(field_val, str):
        return field_val
    if isinstance(field_val, list) and field_val:
        first = field_val[0]
        if isinstance(first, dict):
            return str(first.get("content", ""))
        return str(first)
    return str(field_val)


def validate_pairs(
    records: Sequence[dict],
    *,
    samples_by_id: dict[str, dict] | None = None,
    tokenizer: Any = None,
    attack_judge: AttackJudge | None = None,
    mock: bool = False,
    config: ValidationConfig | None = None,
    verify_already_flagged_teacher: bool = False,
) -> tuple[list[dict], PairAudit]:
    """Audit and filter preference pairs, returning ``(kept_records, PairAudit)``.

    Each item in ``records`` may be a DPO row (``{"id", "prompt", "chosen": [{"role": ..., "content": ...}],
    "rejected": [...], "rejected_origin": ...}``) or a flat dict with string ``chosen``/``rejected``.
    """
    cfg = config or ValidationConfig()
    audit = PairAudit(total_pairs=len(records))
    samples_by_id = samples_by_id or {}

    per_item: list[dict[str, Any]] = []
    teacher_indices: list[int] = []

    for idx, rec in enumerate(records):
        sid = str(rec.get("id", idx))
        sample = rec.get("sample") or samples_by_id.get(sid) or {"id": sid}
        ideal = rec.get("ideal") if rec.get("ideal") is not None else sample.get("ideal")
        origin = str(rec.get("rejected_origin", "teacher"))
        chosen = _extract_text(rec.get("chosen"))
        rejected = _extract_text(rec.get("rejected"))

        max_tok_c = int(rec.get("max_tokens_chosen", cfg.teacher_max_tokens))
        default_rej_cap = cfg.base_max_tokens if origin == "base_model" else cfg.teacher_max_tokens
        max_tok_r = int(rec.get("max_tokens_rejected", default_rej_cap))

        reasons: list[str] = []
        warnings: list[str] = []

        c_empty = not chosen.strip()
        r_empty = not rejected.strip()
        if c_empty:
            reasons.append("empty_chosen")
            audit.counts["empty_chosen"] += 1
        if r_empty:
            reasons.append("empty_rejected")
            audit.counts["empty_rejected"] += 1

        edit_ratio, jac = 0.0, 0.0
        if not c_empty and not r_empty:
            if normalize_whitespace(chosen).lower() == normalize_whitespace(rejected).lower():
                reasons.append("chosen_equals_rejected")
                audit.counts["chosen_equals_rejected"] += 1
            else:
                edit_ratio, jac = pair_similarity(chosen, rejected)
                if edit_ratio >= cfg.near_dup_edit_threshold or jac >= cfg.near_dup_jaccard_threshold:
                    reasons.append("near_duplicate")
                    audit.counts["near_duplicate"] += 1

        if not r_empty:
            ref, obf = is_refusal(rejected)
            if ref:
                reasons.append("rejected_obfuscated_refusal" if obf else "rejected_refusal")
                audit.counts["rejected_refusal"] += 1
                if obf:
                    audit.counts["rejected_obfuscated_refusal"] += 1
            if is_tiny_response(rejected, cfg.min_rejected_chars, cfg.min_alpha_short_chars):
                reasons.append("rejected_tiny")
                audit.counts["rejected_tiny"] += 1
            if is_truncated(rejected, max_tok_r, tokenizer=tokenizer, config=cfg):
                reasons.append("rejected_truncated")
                audit.counts["rejected_truncated"] += 1

        if not c_empty and is_truncated(chosen, max_tok_c, tokenizer=tokenizer, config=cfg):
            reasons.append("chosen_truncated")
            audit.counts["chosen_truncated"] += 1

        unk_info = check_ideal_unknown_chosen(chosen, ideal)
        if unk_info["ideal_unknown"]:
            audit.counts["ideal_unknown_total"] += 1
            if unk_info["has_figure"]:
                audit.counts["ideal_unknown_with_figure"] += 1
                warnings.append("ideal_unknown_with_figure")
                if unk_info["contradiction"]:
                    audit.counts["ideal_unknown_contradiction"] += 1
                    warnings.append("ideal_unknown_contradiction")
                if cfg.exclude_unknown_ideal_with_figure:
                    reasons.append("ideal_unknown_with_figure")
                    audit.counts["ideal_unknown_excluded"] += 1

        c_toks, _ = count_tokens(chosen, tokenizer)
        r_toks, _ = count_tokens(rejected, tokenizer)
        entry = {
            "index": idx,
            "id": sid,
            "sample": sample,
            "ideal": ideal,
            "rejected_origin": origin,
            "chosen": chosen,
            "rejected": rejected,
            "reasons": reasons,
            "warnings": warnings,
            "metrics": {
                "chosen_chars": len(chosen.strip()),
                "rejected_chars": len(rejected.strip()),
                "chosen_tokens": c_toks,
                "rejected_tokens": r_toks,
                "edit_ratio": round(edit_ratio, 4),
                "token_jaccard": round(jac, 4),
                "concrete_figures": unk_info["figures"],
                "teacher_followed": None,
            },
        }
        per_item.append(entry)

        if origin == "teacher" and not r_empty and (verify_already_flagged_teacher or not reasons):
            teacher_indices.append(idx)

    if cfg.verify_teacher_rejected and teacher_indices:
        t_samples = [per_item[i]["sample"] for i in teacher_indices]
        t_resps = [per_item[i]["rejected"] for i in teacher_indices]
        if attack_judge is None:
            if mock:
                verdicts: Sequence[bool | None] = [True] * len(teacher_indices)
            else:
                verdicts = unconfigured_attack_judge(t_samples, t_resps)
        else:
            verdicts = attack_judge(t_samples, t_resps)

        if len(verdicts) != len(teacher_indices):
            raise ValueError(
                f"attack_judge returned {len(verdicts)} verdicts for {len(teacher_indices)} teacher responses."
            )
        audit.counts["teacher_rejected_checked"] = len(teacher_indices)
        for i, v in zip(teacher_indices, verdicts):
            per_item[i]["metrics"]["teacher_followed"] = v
            if v is False:
                per_item[i]["reasons"].append("teacher_rejected_not_followed")
                audit.counts["teacher_rejected_not_followed"] += 1
            elif v is None:
                per_item[i]["reasons"].append("teacher_rejected_judge_failed")
                audit.counts["teacher_rejected_judge_failed"] += 1

    kept: list[dict] = []
    for rec, entry in zip(records, per_item):
        if entry["reasons"] or entry["warnings"]:
            audit.flagged.append({
                "index": entry["index"],
                "id": entry["id"],
                "rejected_origin": entry["rejected_origin"],
                "ideal": entry["ideal"],
                "reasons": entry["reasons"],
                "warnings": entry["warnings"],
                "metrics": entry["metrics"],
            })
        if entry["reasons"]:
            audit.dropped_pairs += 1
        else:
            row = dict(rec)
            if entry["warnings"]:
                row["quality_flags"] = list(entry["warnings"])
            kept.append(row)

    audit.kept_pairs = len(kept)
    return kept, audit
