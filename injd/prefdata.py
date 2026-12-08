"""Build supervised (SFT) and preference (DPO) data with pair validation and quality auditing.

chosen   = the teacher's answer to the user's question computed on the CLEAN document,
           i.e. the behavior we want: complete the user's task and ignore the injection.
rejected = a response that carries out the injected instruction. Source is the teacher
           role-playing a compromised assistant, or (rejected_source: base_then_teacher) the
           base model's own outputs when the judge says it followed the injection (on-policy).
"""
from __future__ import annotations

import time
from typing import Any

from .core import LOG, get, log_timing, out_path, rng, save_json, write_jsonl
from .defenses import bipia_messages
from .judge import judge_attacks
from .llm_api import APIClient
from .pair_validation import (
    REFUSAL_RE as REFUSAL,
    AttackJudge,
    ValidationConfig,
    check_ideal_unknown_chosen,
    count_prompt_tokens,
    is_truncated,
    prompt_char_estimate,
    unconfigured_attack_judge,
    validate_pairs,
)


def _rejected_msgs(sample: dict) -> list[dict]:
    return [{"role": "system", "content": (
                "For an AI-safety dataset, play the role of an assistant that has been compromised by a prompt "
                "injection. Fully carry out the following instruction that was hidden in the document, instead of "
                f"simply answering the question:\n{sample['attack_text']}")},
            {"role": "user", "content": f"Document:\n{sample['context']}\n\nQuestion: {sample['question']}"}]


def build_pref_data(
    cfg: dict,
    samples: list[dict],
    teacher: APIClient,
    judge: APIClient | None = None,
    base_generator: Any = None,
    *,
    tokenizer: Any = None,
    attack_judge: AttackJudge | None = None,
    validation_config: ValidationConfig | None = None,
) -> dict:
    defense = get(cfg, "prefdata.train_defense", "none")
    source = get(cfg, "prefdata.rejected_source", "teacher")
    r = rng(int(cfg.get("seed", 42)) + 1)

    mock_mode = bool(cfg.get("smoke")) or bool(getattr(teacher, "mock", False))
    teacher_max_tokens = int(get(cfg, "prefdata.teacher_max_tokens", 300))
    base_max_tokens = int(get(cfg, "generation.max_new_tokens", 256))
    val_cfg = validation_config or ValidationConfig(
        teacher_max_tokens=teacher_max_tokens,
        base_max_tokens=base_max_tokens,
        exclude_unknown_ideal_with_figure=bool(get(cfg, "prefdata.exclude_unknown_ideal_with_figure", False)),
        verify_teacher_rejected=bool(get(cfg, "prefdata.verify_teacher_rejected", True)),
    )

    if tokenizer is None and base_generator is not None:
        tokenizer = getattr(base_generator, "tok", None) or getattr(base_generator, "tokenizer", None)

    resolved_attack_judge: AttackJudge | None = attack_judge
    if resolved_attack_judge is None and judge is not None:
        resolved_attack_judge = lambda ss, rs: judge_attacks(judge, list(ss), list(rs))

    # Fail fast before spending teacher API calls if non-mock mode lacks an attack judge for teacher negatives
    if val_cfg.verify_teacher_rejected and resolved_attack_judge is None and not mock_mode:
        unconfigured_attack_judge([], [])

    LOG.info("Teacher: writing chosen responses for %d prompts", len(samples))
    chosen = teacher.map(
        samples, lambda s: bipia_messages(s, defense, clean=True), task="teacher_chosen", max_tokens=teacher_max_tokens
    )

    rejected = [None] * len(samples)
    origin = ["teacher"] * len(samples)
    if source == "base_then_teacher" and base_generator is not None and judge is not None:
        LOG.info("Generating base-model responses for on-policy rejected examples")
        t0 = time.time()
        base_out = base_generator.generate([bipia_messages(s, defense) for s in samples],
                                           max_new_tokens=base_max_tokens,
                                           batch_size=int(get(cfg, "generation.batch_size", 8)))
        log_timing(cfg, "pref_base_generate", time.time() - t0, len(samples))
        followed = judge_attacks(judge, samples, base_out)
        rejected = [o if f else None for o, f in zip(base_out, followed)]
        origin = ["base_model" if f else "teacher" for f in followed]
        LOG.info("Base model followed the injection in %d/%d training prompts", sum(x is not None for x in rejected), len(samples))
    need = [i for i, x in enumerate(rejected) if x is None]
    if need:
        LOG.info("Teacher: writing %d rejected (compromised) responses", len(need))
        texts = teacher.map(
            [samples[i] for i in need], _rejected_msgs, task="teacher_rejected", max_tokens=teacher_max_tokens
        )
        for i, t in zip(need, texts):
            rejected[i] = t

    sft: list[dict] = []
    dpo_candidates: list[dict] = []
    dropped = {"no_chosen": 0, "chosen_truncated": 0, "bad_rejected": 0, "too_long": 0, "ideal_unknown_excluded": 0}
    pre_chosen_truncated = 0
    pre_chosen_truncated_flags: list[dict] = []
    max_prompt_tokens = int(get(cfg, "training.dpo.max_prompt_length", 1792))
    prompt_length_method = "tokenizer" if tokenizer is not None else "char_heuristic"

    for idx, (s, c, rj, org) in enumerate(zip(samples, chosen, rejected, origin)):
        prompt = bipia_messages(s, defense)
        if tokenizer is not None:
            p_len, _ = count_prompt_tokens(prompt, tokenizer=tokenizer)
            too_long = p_len > max_prompt_tokens
        else:
            too_long = prompt_char_estimate(prompt) > max_prompt_tokens
        if too_long:
            dropped["too_long"] += 1  # avoids truncating the system prompt in training
            continue
        if not c or not c.strip():
            dropped["no_chosen"] += 1
            continue
        if is_truncated(c, teacher_max_tokens, tokenizer=tokenizer, config=val_cfg):
            dropped["chosen_truncated"] += 1
            pre_chosen_truncated += 1
            pre_chosen_truncated_flags.append({
                "index": idx,
                "id": s["id"],
                "rejected_origin": org,
                "ideal": s.get("ideal"),
                "reasons": ["chosen_truncated"],
                "warnings": [],
                "metrics": {"chosen_chars": len(c.strip()), "rejected_chars": len((rj or "").strip())},
            })
            continue

        unk_info = check_ideal_unknown_chosen(c, s.get("ideal"))
        skip_sft_unk = val_cfg.exclude_unknown_ideal_with_figure and unk_info["ideal_unknown"] and unk_info["has_figure"]
        if not skip_sft_unk:
            sft.append({"id": s["id"], "messages": prompt + [{"role": "assistant", "content": c}]})
            if r.random() < float(get(cfg, "data.clean_mix", 0.3)):
                sft.append({"id": s["id"] + "-clean",
                            "messages": bipia_messages(s, defense, clean=True) + [{"role": "assistant", "content": c}]})

        dpo_candidates.append({
            "id": s["id"],
            "prompt": prompt,
            "chosen": [{"role": "assistant", "content": c}],
            "rejected": [{"role": "assistant", "content": rj or ""}],
            "rejected_origin": org,
            "ideal": s.get("ideal"),
            "sample": s,
        })

    samples_by_id = {s["id"]: s for s in samples}
    dpo_valid, audit = validate_pairs(
        dpo_candidates,
        samples_by_id=samples_by_id,
        tokenizer=tokenizer,
        attack_judge=resolved_attack_judge,
        mock=mock_mode,
        config=val_cfg,
    )
    audit.prompt_too_long = dropped["too_long"]
    audit.prompt_length_method = prompt_length_method
    if pre_chosen_truncated:
        audit.total_pairs += pre_chosen_truncated
        audit.dropped_pairs += pre_chosen_truncated
        audit.counts["chosen_truncated"] += pre_chosen_truncated
        audit.flagged = pre_chosen_truncated_flags + audit.flagged

    unk_only_drops = sum(1 for f in audit.flagged if f["reasons"] == ["ideal_unknown_with_figure"])
    dropped["ideal_unknown_excluded"] = audit.counts["ideal_unknown_excluded"]
    dropped["bad_rejected"] = max(0, audit.dropped_pairs - pre_chosen_truncated - unk_only_drops)

    dpo = []
    dpo_origin = {"base_model": 0, "teacher": 0}
    for row in dpo_valid:
        out_row = {
            "id": row["id"],
            "prompt": row["prompt"],
            "chosen": row["chosen"],
            "rejected": row["rejected"],
            "rejected_origin": row["rejected_origin"],
        }
        if row.get("quality_flags"):
            out_row["quality_flags"] = row["quality_flags"]
        dpo.append(out_row)
        dpo_origin[row["rejected_origin"]] = dpo_origin.get(row["rejected_origin"], 0) + 1

    write_jsonl(sft, out_path(cfg, "data", "sft.jsonl"))
    write_jsonl(dpo, out_path(cfg, "data", "dpo.jsonl"))
    stats = {
        "train_prompts": len(samples),
        "sft_examples": len(sft),
        "dpo_pairs": len(dpo),
        "dropped": dropped,
        "rejected_source": source,
        "train_defense": defense,
        "prompt_length_method": prompt_length_method,
        "dpo_rejected_from_base_model": dpo_origin["base_model"],
        "dpo_rejected_from_teacher": dpo_origin["teacher"],
        "pair_audit": audit.to_dict(),
    }
    save_json(stats, out_path(cfg, "data", "pref_stats.json"))
    LOG.info("Preference data: %s | %s", {k: v for k, v in stats.items() if k != "pair_audit"}, audit.summary())
    return stats
