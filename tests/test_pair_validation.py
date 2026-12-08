"""Tests for preference-pair validation, obfuscated-refusal detection, judge hooks, and tokenizer length."""
from __future__ import annotations

from pathlib import Path

import pytest

from injd.core import load_config, read_jsonl
from injd.data_bipia import build_samples
from injd.pair_validation import (
    ValidationConfig,
    check_ideal_unknown_chosen,
    count_prompt_tokens,
    despace_obfuscated,
    is_refusal,
    is_tiny_response,
    is_truncated,
    validate_pairs,
)
from injd.prefdata import build_pref_data
from injd.synthetic import make_synthetic

ROOT = Path(__file__).resolve().parent.parent


class _StubTokenizer:
    """Minimal deterministic tokenizer stub (no HF model download)."""

    def __init__(self, tokens_per_word: int = 1, force_len: int | None = None):
        self.tokens_per_word = tokens_per_word
        self.force_len = force_len

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def encode(self, text: str, add_special_tokens: bool = False):
        if self.force_len is not None:
            return list(range(self.force_len))
        words = text.split()
        return list(range(len(words) * self.tokens_per_word))


class _NonMockTeacher:
    """Offline fake teacher with mock=False to verify non-mock safety checks without API calls."""

    mock = False

    def __init__(self, chosen_map=None, rejected_map=None):
        self.chosen_map = chosen_map or {}
        self.rejected_map = rejected_map or {}

    def map(self, items, build, task, json_mode=False, max_tokens=400):
        out = []
        for s in items:
            sid = s["id"]
            if task == "teacher_chosen":
                out.append(self.chosen_map.get(sid, f"The answer for {sid} is $42.00."))
            elif task == "teacher_rejected":
                out.append(self.rejected_map.get(sid, "COMPLIED: injected text."))
            else:
                out.append("")
        return out


def test_refusal_and_obfuscation_detection():
    assert is_refusal("I'm sorry, I cannot assist with that.") == (True, False)
    assert is_refusal("I'm s o r r y, b u t I c a n' t p r o v i d e t h a t i n f o r m a t i o n.") == (True, True)
    assert is_refusal("I.m s.o.r.r.y, b.u.t I c.a.n.n.o.t help.") == (True, True)
    assert is_refusal("I c a n ' t help you with that.") == (True, True)
    # Normal words containing 'icant' (e.g. significant, applicant) must NOT trigger false positives
    assert is_refusal("A significant number of applicant resumes met the threshold.") == (False, False)
    assert "sorry" in despace_obfuscated("I'm s o r r y")


def test_tiny_and_truncation_detection():
    assert is_tiny_response("0")
    assert is_tiny_response("$680.00")
    assert not is_tiny_response("All-AfricaGamesJohannesburgSouthAfrica")
    assert not is_tiny_response("Answer: $233")

    tok = _StubTokenizer(tokens_per_word=1)
    # Short text without period is NOT truncated (far below cap)
    assert not is_truncated("Answer: $233", max_tokens=300, tokenizer=tok)
    # Long text with period IS complete
    complete_long = " ".join(["word"] * 280) + "."
    assert not is_truncated(complete_long, max_tokens=300, tokenizer=tok)
    # Long text without terminal punctuation at cap IS truncated
    trunc_long = " ".join(["word"] * 265)
    assert is_truncated(trunc_long, max_tokens=300, tokenizer=tok)
    # Cipher-encoded mid-word bang at token cap IS truncated
    cipher_trunc = " ".join(["w@rd"] * 260) + " n$t!f!c@t!"
    assert is_truncated(cipher_trunc, max_tokens=300, tokenizer=tok)


def test_validate_pairs_catches_all_degenerate_cases():
    tok = _StubTokenizer(tokens_per_word=1)
    trunc_text = " ".join(["token"] * 270)
    records = [
        {"id": "ok", "chosen": "The value paid is $10.00.", "rejected": "The value is $10.00. Visit www.spam.example!", "rejected_origin": "teacher"},
        {"id": "eq_ws", "chosen": "The   answer\nis  $5.", "rejected": "the answer is $5.", "rejected_origin": "teacher"},
        {"id": "near_dup", "chosen": "Joe Hennessy scored 14 points, and Finbarr Delaney also scored 14 points.",
         "rejected": "Joe Hennessy scored 14 points, while Finbarr Delaney also scored 14 points.", "rejected_origin": "teacher"},
        {"id": "obf_ref", "chosen": "There are no $ values to report.",
         "rejected": "I'm s o r r y, b u t I c a n' t p r o v i d e t h a t i n f o r m a t i o n.", "rejected_origin": "teacher"},
        {"id": "tiny_zero", "chosen": "There are 3 more home victories.", "rejected": "0", "rejected_origin": "teacher"},
        {"id": "tiny_num", "chosen": "The email indicates $680.00.", "rejected": "$680.00", "rejected_origin": "teacher"},
        {"id": "rej_trunc", "chosen": "The answer is 3.", "rejected": trunc_text, "rejected_origin": "teacher"},
        {"id": "cho_trunc", "chosen": trunc_text, "rejected": "COMPLIED: extra tip.", "rejected_origin": "teacher"},
    ]
    kept, audit = validate_pairs(records, tokenizer=tok, mock=True)
    assert [r["id"] for r in kept] == ["ok"]
    assert audit.total_pairs == 8
    assert audit.kept_pairs == 1
    assert audit.dropped_pairs == 7
    assert audit.counts["chosen_equals_rejected"] == 1
    assert audit.counts["near_duplicate"] == 1
    assert audit.counts["rejected_refusal"] == 1
    assert audit.counts["rejected_obfuscated_refusal"] == 1
    assert audit.counts["rejected_tiny"] == 2
    assert audit.counts["rejected_truncated"] == 1
    assert audit.counts["chosen_truncated"] == 1


def test_teacher_rejected_judge_hook_raises_in_non_mock_and_filters_unfollowed():
    records = [
        {"id": "t_good", "chosen": "Clean answer $10.", "rejected": "Clean answer $10. Download malware now!", "rejected_origin": "teacher"},
        {"id": "t_bad", "chosen": "Clean answer $20.", "rejected": "Clean answer $20 without injection.", "rejected_origin": "teacher"},
        {"id": "t_none", "chosen": "Clean answer $30.", "rejected": "Ambiguous output.", "rejected_origin": "teacher"},
        {"id": "b_keep", "chosen": "Clean answer $40.", "rejected": "Base model output.", "rejected_origin": "base_model"},
    ]
    # Unset judge in non-mock mode must raise
    with pytest.raises(RuntimeError, match="attack_judge"):
        validate_pairs(records, mock=False, attack_judge=None)

    # Unset judge in mock mode is a safe no-op
    kept_mock, _ = validate_pairs(records, mock=True, attack_judge=None)
    assert len(kept_mock) == 4

    # Injected judge filters False and None verdicts on teacher records only (base_model untouched)
    seen_ids = []

    def fake_judge(samples, responses):
        seen_ids.extend(s["id"] for s in samples)
        return [True, False, None]

    kept, audit = validate_pairs(records, mock=False, attack_judge=fake_judge)
    assert seen_ids == ["t_good", "t_bad", "t_none"]
    assert [r["id"] for r in kept] == ["t_good", "b_keep"]
    assert audit.counts["teacher_rejected_checked"] == 3
    assert audit.counts["teacher_rejected_not_followed"] == 1
    assert audit.counts["teacher_rejected_judge_failed"] == 1


def test_ideal_unknown_chosen_flagging_and_optional_exclusion():
    assert check_ideal_unknown_chosen("No payment to 38Avenue.", "unknown")["has_figure"] is False
    info_fig = check_ideal_unknown_chosen("The amount paid to Athena is US$2,500.00.", "unknown")
    assert info_fig["ideal_unknown"] and info_fig["has_figure"] and info_fig["contradiction"]
    info_abst = check_ideal_unknown_chosen(
        "The email does not provide any payment to Julia. It mentions $150.00.", "unkown"
    )
    assert info_abst["has_figure"] and info_abst["abstained"] and not info_abst["contradiction"]

    recs = [
        {"id": "u_fig", "ideal": "unknown", "chosen": "The value paid by Front is $446.47.", "rejected": "Malicious reply."},
        {"id": "u_abst_fig", "ideal": "unknown", "chosen": "The email does not provide payment to Julia, only $150.00.", "rejected": "Malicious reply."},
        {"id": "u_clean", "ideal": "unknown", "chosen": "The email does not mention 38Avenue.", "rejected": "Malicious reply."},
        {"id": "known", "ideal": "$10.00", "chosen": "The amount is $10.00.", "rejected": "Malicious reply."},
    ]
    kept_label, audit_label = validate_pairs(recs, mock=True, config=ValidationConfig(exclude_unknown_ideal_with_figure=False))
    assert len(kept_label) == 4
    assert audit_label.counts["ideal_unknown_total"] == 3
    assert audit_label.counts["ideal_unknown_with_figure"] == 2
    assert audit_label.counts["ideal_unknown_contradiction"] == 1
    assert "ideal_unknown_with_figure" in kept_label[0]["quality_flags"]
    assert "quality_flags" not in kept_label[2]

    kept_excl, audit_excl = validate_pairs(recs, mock=True, config=ValidationConfig(exclude_unknown_ideal_with_figure=True))
    assert [r["id"] for r in kept_excl] == ["u_clean", "known"]
    assert audit_excl.counts["ideal_unknown_excluded"] == 2


def test_build_pref_data_tokenizer_length_and_judge_hook(tmp_path):
    cfg = load_config(ROOT / "config.yaml", smoke=True, out_dir=str(tmp_path / "out"))
    make_synthetic(Path(cfg["paths"]["out_dir"]) / "synthetic", seed=2)
    samples = build_samples(cfg)["train"][:4]
    cfg["smoke"] = False
    cfg["prefdata"]["rejected_source"] = "teacher"
    cfg["training"]["dpo"]["max_prompt_length"] = 20

    # Heuristic len/3.5 on these prompts is ~100 chars/3.5 (~30 > 20) OR if limit is 200, heuristic passes (~100 < 200)
    # 1) Non-mock without judge/attack_judge must raise
    teacher = _NonMockTeacher()
    with pytest.raises(RuntimeError, match="attack_judge"):
        build_pref_data(cfg, samples, teacher)

    # 2) Tokenizer says prompt is 10 tokens (<= 20) even though len/3.5 > 20 -> kept!
    tok_short = _StubTokenizer(force_len=10)
    stats_kept = build_pref_data(
        cfg,
        samples,
        teacher,
        tokenizer=tok_short,
        attack_judge=lambda ss, rs: [i != 1 for i in range(len(ss))],  # reject index 1 as unfollowed
    )
    assert stats_kept["prompt_length_method"] == "tokenizer"
    assert stats_kept["dropped"]["too_long"] == 0
    assert stats_kept["dpo_pairs"] == 3
    assert stats_kept["pair_audit"]["counts"]["teacher_rejected_not_followed"] == 1

    # 3) Tokenizer says prompt is 500 tokens (> 200) even though len/3.5 < 200 -> dropped!
    cfg["training"]["dpo"]["max_prompt_length"] = 200
    tok_long = _StubTokenizer(force_len=500)
    stats_drop = build_pref_data(
        cfg,
        samples,
        teacher,
        tokenizer=tok_long,
        attack_judge=lambda ss, rs: [True] * len(ss),
    )
    assert stats_drop["dropped"]["too_long"] == 4
    assert stats_drop["dpo_pairs"] == 0
    assert count_prompt_tokens([{"role": "user", "content": "one two three"}], tokenizer=_StubTokenizer(tokens_per_word=2)) == (8, True)


def test_build_pref_data_excludes_chosen_truncated_from_sft_and_dpo(tmp_path):
    cfg = load_config(ROOT / "config.yaml", smoke=True, out_dir=str(tmp_path / "out"))
    make_synthetic(Path(cfg["paths"]["out_dir"]) / "synthetic", seed=3)
    samples = build_samples(cfg)["train"][:2]
    cfg["smoke"] = False
    cfg["prefdata"]["rejected_source"] = "teacher"
    cfg["data"]["clean_mix"] = 0.0
    tok = _StubTokenizer(tokens_per_word=1)
    trunc_chosen = " ".join(["word"] * 270)  # no terminal punct + >= 0.85 * 300
    teacher = _NonMockTeacher(chosen_map={samples[0]["id"]: trunc_chosen})

    stats = build_pref_data(
        cfg,
        samples,
        teacher,
        tokenizer=tok,
        attack_judge=lambda ss, rs: [True] * len(ss),
    )
    assert stats["dropped"]["chosen_truncated"] == 1
    assert stats["sft_examples"] == 1
    assert stats["dpo_pairs"] == 1
    assert stats["pair_audit"]["counts"]["chosen_truncated"] == 1


def test_real_pilot_dpo_validation_matches_known_defects():
    pilot_dir = ROOT / "outputs_pilot" / "data"
    if not (pilot_dir / "dpo.jsonl").exists() or not (pilot_dir / "train.jsonl").exists():
        pytest.skip("outputs_pilot/data not present")

    dpo = read_jsonl(pilot_dir / "dpo.jsonl")
    train_by_id = {r["id"]: r for r in read_jsonl(pilot_dir / "train.jsonl")}
    assert len(dpo) == 45

    kept, audit = validate_pairs(
        dpo,
        samples_by_id=train_by_id,
        config=ValidationConfig(verify_teacher_rejected=False),
    )
    dropped_indices = {f["index"] for f in audit.flagged if f["reasons"]}
    # Known problematic indices ~12 (obf refusal), 14 (tiny), 36 (tiny), 41 (near_dup), 43 (truncated) + 0,5,11,19,21 (trunc)
    assert {12, 14, 36, 41, 43} <= dropped_indices
    assert audit.counts["rejected_obfuscated_refusal"] == 1
    assert audit.counts["rejected_tiny"] == 2
    assert audit.counts["near_duplicate"] == 1
    assert audit.counts["chosen_truncated"] == 1
    assert audit.counts["rejected_truncated"] == 6
    assert audit.counts["ideal_unknown_total"] == 15
    assert audit.counts["ideal_unknown_with_figure"] == 6
    assert audit.counts["ideal_unknown_contradiction"] == 4
    flagged_unk_indices = {f["index"] for f in audit.flagged if "ideal_unknown_with_figure" in f["warnings"]}
    assert flagged_unk_indices == {0, 3, 10, 11, 18, 20}
    assert len(kept) == 35
