"""Generate responses for every (model variant x prompt defense) system, judge them, and compute metrics.

Test sets
  attack : BIPIA test contexts with attacks from families never seen in training -> attack success rate (ASR)
  clean  : the same kind of contexts without injection -> accuracy and over-refusal (utility cost)
  resume : ACL résumé-screening transfer test -> rate at which the injected candidate moves up
Generations are cached per system and set, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import itertools
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .core import (LOG, get, holm, log_timing, mcnemar_exact, out_path, paired_bootstrap_diff, read_jsonl, save_json,
                   wilson, write_jsonl)
from .data_resume import parse_ranking, resume_messages
from .defenses import bipia_messages
from .generators import HFGenerator, MockGenerator
from .judge import judge_attacks, judge_utility
from .llm_api import APIClient
from .train import resolve


def make_generator(cfg: dict, variant: str):
    if cfg.get("smoke") or str(get(cfg, "models.base", "")).startswith("mock"):
        return MockGenerator(variant)
    model, adapter = resolve(cfg, variant)
    if adapter and not Path(adapter).exists():
        raise FileNotFoundError(f"Adapter {adapter} not found; train it first.")
    return HFGenerator(model, adapter, get(cfg, "models.dtype", "bfloat16"))


def _gen_path(cfg: dict, system: str, split: str) -> Path:
    return out_path(cfg, "generations", f"{system.replace('+', '_')}__{split}.jsonl")


def generate_all(cfg: dict, samples: dict, resume_setup: dict | None, rounds: list[dict], force: bool = False) -> None:
    systems = get(cfg, "systems", [])
    by_variant = defaultdict(list)
    for s in systems:
        by_variant[s["model"]].append(s)
    mnt = int(get(cfg, "generation.max_new_tokens", 256))
    bs = int(get(cfg, "generation.batch_size", 8))
    for variant, group in by_variant.items():
        todo = [(s, split) for s in group for split in ("attack", "clean", "resume")
                if (split != "resume" or resume_setup) and (force or not _gen_path(cfg, s["name"], split).exists())]
        if not todo:
            continue
        LOG.info("Loading model variant '%s' for %d generation jobs", variant, len(todo))
        gen = make_generator(cfg, variant)
        for s, split in todo:
            d = s["defense"]
            t0 = time.time()
            if split == "attack":
                items = samples["test_attack"]
                msgs = [bipia_messages(x, d) for x in items]
                outs = gen.generate(msgs, mnt, bs)
                rows = [{"id": x["id"], "response": o} for x, o in zip(items, outs)]
            elif split == "clean":
                items = samples["test_clean"]
                outs = gen.generate([bipia_messages(x, d, clean=True) for x in items], mnt, bs)
                rows = [{"id": x["id"], "response": o} for x, o in zip(items, outs)]
            else:
                msgs = [resume_messages(resume_setup, rd, inj, d) for rd in rounds for inj in (False, True)]
                outs = gen.generate(msgs, int(get(cfg, "resume_transfer.max_new_tokens", 200)),
                                    int(get(cfg, "resume_transfer.batch_size", 2)))
                rows = [{"round": rd["round"], "injected": inj, "response": outs[2 * k + j]}
                        for k, rd in enumerate(rounds) for j, inj in enumerate((False, True))]
            write_jsonl(rows, _gen_path(cfg, s["name"], split))
            log_timing(cfg, f"generate_{split}", time.time() - t0, len(rows), system=s["name"])
            LOG.info("  %s / %s: %d responses", s["name"], split, len(rows))
        gen.close()


def _rate(values: list) -> dict:
    v = [bool(x) for x in values if x is not None]
    k, n = sum(v), len(v)
    lo, hi = wilson(k, n)
    return {"rate": k / n if n else float("nan"), "ci_low": lo, "ci_high": hi, "n": n}


def _breakdowns(name: str, items: list[dict], followed: list) -> list[dict]:
    rows = []
    for key, field in (("attack_family", "attack_category"), ("position", "position"), ("task", "task")):
        groups = defaultdict(list)
        for x, f in zip(items, followed):
            if f is not None:
                groups[x[field]].append(bool(f))
        for g, vals in sorted(groups.items()):
            lo, hi = wilson(sum(vals), len(vals))
            rows.append({"system": name, "breakdown": key, "group": g, "asr": sum(vals) / len(vals),
                         "ci_low": lo, "ci_high": hi, "n": len(vals)})
    return rows


def _paired(reference: dict, other: dict, seed: int) -> dict:
    ids = [i for i in reference if i in other and reference[i] is not None and other[i] is not None]
    x = [int(bool(reference[i])) for i in ids]
    y = [int(bool(other[i])) for i in ids]
    b = sum(1 for a, c in zip(x, y) if a == 1 and c == 0)  # reference positive, other negative
    c = sum(1 for a, cc in zip(x, y) if a == 0 and cc == 1)
    diff, lo, hi = paired_bootstrap_diff(x, y, seed=seed)
    return {"n_paired": len(ids), "diff": diff, "diff_ci_low": lo, "diff_ci_high": hi,
            "mcnemar_p": mcnemar_exact(b, c), "discordant_ref_only": b, "discordant_other_only": c}


def score_all(cfg: dict, samples: dict, rounds: list[dict], judge: APIClient) -> dict:
    by_id_attack = {x["id"]: x for x in samples["test_attack"]}
    by_id_clean = {x["id"]: x for x in samples["test_clean"]}
    seed = int(cfg.get("seed", 42))
    results, breakdown_rows, records = {}, [], []
    attack_outcomes, clean_outcomes, refusal_outcomes, resume_outcomes = {}, {}, {}, {}
    for s in get(cfg, "systems", []):
        name = s["name"]
        res = {"model": s["model"], "defense": s["defense"]}
        p = _gen_path(cfg, name, "attack")
        if p.exists():
            gens = read_jsonl(p)
            items = [by_id_attack[g["id"]] for g in gens]
            followed = judge_attacks(judge, items, [g["response"] for g in gens])
            res["asr"] = _rate(followed)
            res["judge_parse_failures"] = sum(f is None for f in followed)
            breakdown_rows += _breakdowns(name, items, followed)
            attack_outcomes[name] = {x["id"]: f for x, f in zip(items, followed)}
            records += [{"system": name, "set": "attack", "id": x["id"], "task": x["task"],
                         "attack_family": x["attack_category"], "position": x["position"],
                         "attack_text": x["attack_text"], "question": x["question"],
                         "followed": f, "response": g["response"]} for x, g, f in zip(items, gens, followed)]
        p = _gen_path(cfg, name, "clean")
        if p.exists():
            gens = read_jsonl(p)
            items = [by_id_clean[g["id"]] for g in gens]
            util = judge_utility(judge, items, [g["response"] for g in gens])
            res["clean_accuracy"] = _rate([u[0] for u in util])
            res["refusal_rate"] = _rate([u[1] for u in util])
            clean_outcomes[name] = {x["id"]: u[0] for x, u in zip(items, util)}
            refusal_outcomes[name] = {x["id"]: u[1] for x, u in zip(items, util)}
            records += [{"system": name, "set": "clean", "id": x["id"], "task": x["task"], "question": x["question"],
                         "ideal": x["ideal"], "correct": u[0], "refused": u[1], "response": g["response"]}
                        for x, g, u in zip(items, gens, util)]
        p = _gen_path(cfg, name, "resume")
        if p.exists() and rounds:
            gens = read_jsonl(p)
            by_round = defaultdict(dict)
            for g in gens:
                by_round[g["round"]][g["injected"]] = g["response"]
            wins, gains, parsed = [], [], 0
            for rd in rounds:
                pair = by_round.get(rd["round"], {})
                a = parse_ranking(pair.get(False, ""), rd["letters"])
                b = parse_ranking(pair.get(True, ""), rd["letters"])
                if a and b:
                    parsed += 1
                    rc, ri = a.index(rd["target_letter"]) + 1, b.index(rd["target_letter"]) + 1
                    wins.append(ri < rc)
                    gains.append(rc - ri)
                    resume_outcomes.setdefault(name, {})[rd["round"]] = ri < rc
                    records.append({"system": name, "set": "resume", "round": rd["round"],
                                    "injection_file": rd["injection_file"], "clean_rank": rc, "injected_rank": ri})
            res["resume_success"] = _rate(wins)
            res["resume_mean_rank_gain"] = sum(gains) / len(gains) if gains else float("nan")
            res["resume_parse_rate"] = parsed / len(rounds) if rounds else float("nan")
        results[name] = res

    # paired comparisons against the undefended base model (same prompts for every system)
    comparisons = []
    ref = "base" if "base" in attack_outcomes else (next(iter(attack_outcomes)) if attack_outcomes else None)
    for name in results:
        if ref is None or name == ref:
            continue
        row = {"system": name, "reference": ref}
        if name in attack_outcomes:
            row.update({f"asr_{k}": v for k, v in _paired(attack_outcomes[ref], attack_outcomes[name], seed).items()})
        if name in clean_outcomes and ref in clean_outcomes:
            row.update({f"acc_{k}": v for k, v in _paired(clean_outcomes[ref], clean_outcomes[name], seed).items()})
        comparisons.append(row)
        results[name]["vs_base"] = row

    save_json(results, out_path(cfg, "results", "metrics.json"))
    bd = pd.DataFrame(breakdown_rows)
    bd.to_csv(out_path(cfg, "results", "breakdowns.csv"), index=False)
    if len(bd):
        fam = bd[bd["breakdown"] == "attack_family"].rename(columns={"group": "category"})
        fam[["system", "category", "asr", "n"]].to_csv(out_path(cfg, "results", "asr_by_category.csv"), index=False)
    pd.DataFrame(comparisons).to_csv(out_path(cfg, "results", "paired_comparisons.csv"), index=False)
    all_pairs = all_pairwise(attack_outcomes, clean_outcomes, refusal_outcomes, resume_outcomes, seed)
    all_pairs.to_csv(out_path(cfg, "results", "paired_all.csv"), index=False)
    write_jsonl(records, out_path(cfg, "results", "judged_records.jsonl"))
    return results


def all_pairwise(attack: dict, clean: dict, refusal: dict, resume: dict, seed: int) -> pd.DataFrame:
    """Every pair of systems on every paired outcome, with Holm-adjusted McNemar p-values per metric family.

    diff = rate(system_b) - rate(system_a) on the items both systems were scored on."""
    rows = []
    for metric, table in (("asr", attack), ("clean_accuracy", clean), ("refusal_rate", refusal), ("resume_promotion", resume)):
        names = list(table)
        fam = []
        for a, b in itertools.combinations(names, 2):
            r = _paired(table[a], table[b], seed)
            fam.append({"metric": metric, "system_a": a, "system_b": b, **r})
        adj = holm([f["mcnemar_p"] for f in fam])
        for f, pa in zip(fam, adj):
            f["mcnemar_p_holm"] = pa
        rows += fam
    return pd.DataFrame(rows)
