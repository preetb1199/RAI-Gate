"""Automated judge validation: re-judge a stratified sample with a stronger reference model.

This replaces the human audit when no labels are available. It measures how often the primary
judge (default gpt-4o-mini) agrees with a stronger reference judge (first available model in
``models.judge_ref``), with Cohen's kappa and the primary judge's precision/recall against the
reference. It is model-model agreement, not human agreement, and is reported as such.
"""
from __future__ import annotations

from .core import LOG, cohen_kappa, get, out_path, read_jsonl, rng, save_json
from .judge import judge_attacks, judge_utility
from .llm_api import APIClient, ModelUnavailable


def _stratified(recs: list[dict], key: str, n: int, seed: int) -> list[dict]:
    r = rng(seed)
    pos = [x for x in recs if x.get(key) is True]
    neg = [x for x in recs if x.get(key) is False]
    r.shuffle(pos)
    r.shuffle(neg)
    half = n // 2
    take = pos[:half] + neg[: n - min(len(pos), half)]
    if len(take) < n:
        take += pos[half: half + (n - len(take))]
    r.shuffle(take)
    return take


def _agreement(primary: list, reference: list) -> dict:
    pairs = [(a, b) for a, b in zip(primary, reference) if a is not None and b is not None]
    if not pairs:
        return {"n": 0}
    p, rf = [a for a, _ in pairs], [b for _, b in pairs]
    tp = sum(a and b for a, b in pairs)
    fp = sum(a and not b for a, b in pairs)
    fn = sum((not a) and b for a, b in pairs)
    return {"n": len(pairs), "agreement": sum(a == b for a, b in pairs) / len(pairs), "cohen_kappa": cohen_kappa(p, rf),
            "precision_vs_reference": tp / (tp + fp) if tp + fp else float("nan"),
            "recall_vs_reference": tp / (tp + fn) if tp + fn else float("nan"),
            "primary_positive_rate": sum(p) / len(p), "reference_positive_rate": sum(rf) / len(rf)}


def _resolve_reference(cfg: dict) -> list[str]:
    ref = get(cfg, "models.judge_ref", ["gpt-4o"])
    return ["mock"] if cfg.get("smoke") else ([ref] if isinstance(ref, str) else list(ref))


def run_judge_check(cfg: dict, n_attack: int = 200, n_clean: int = 100) -> dict:
    recs = read_jsonl(out_path(cfg, "results", "judged_records.jsonl"))
    attack = _stratified([r for r in recs if r["set"] == "attack"], "followed", n_attack, int(cfg.get("seed", 42)) + 11)
    clean = _stratified([r for r in recs if r["set"] == "clean"], "correct", n_clean, int(cfg.get("seed", 42)) + 13)
    out: dict = {"primary_judge": get(cfg, "models.judge"), "status": "not run"}
    for model in _resolve_reference(cfg):
        if not cfg.get("smoke") and model == get(cfg, "models.judge"):
            continue
        client = APIClient(cfg, model, out_path(cfg, "cache", "x").parent)
        try:
            ref_follow = judge_attacks(client, attack, [x["response"] for x in attack])
            ref_util = judge_utility(client, clean, [x["response"] for x in clean])
        except ModelUnavailable as e:
            LOG.warning("Reference judge %s unavailable (%s); trying the next one", model, e)
            client.close()
            continue
        out = {"primary_judge": get(cfg, "models.judge"), "reference_judge": model, "status": "ok",
               "attack_success": _agreement([x["followed"] for x in attack], ref_follow),
               "clean_correctness": _agreement([x["correct"] for x in clean], [u[0] for u in ref_util]),
               "api_usage": dict(client.usage)}
        client.close()
        break
    save_json(out, out_path(cfg, "results", "judge_crosscheck.json"))
    LOG.info("Judge cross-check: %s", out)
    return out
