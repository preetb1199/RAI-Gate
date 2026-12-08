"""Turn measured results into research-question answers and inferences.

Every sentence is generated from saved metrics with explicit rules, so nothing is hand-written or
inflated. A difference is called *significant* only when the Holm-adjusted exact McNemar p-value is
below 0.05 AND the paired bootstrap 95% CI of the difference excludes zero.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from .core import out_path
from .report import _best_prompt_defense_name, results_table

ALPHA = 0.05


def nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def pct(x) -> str:
    return "n/a" if nan(x) else f"{100 * x:.1f}%"


def pts(x) -> str:
    return "n/a" if nan(x) else f"{100 * x:+.1f} pts"


def pfmt(p) -> str:
    return "n/a" if nan(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def peq(p) -> str:
    """'p<0.001' or 'p=0.042' for use inside sentences."""
    return "p n/a" if nan(p) else ("p<0.001" if p < 0.001 else f"p={p:.3f}")


def _load(cfg: dict) -> dict:
    res = out_path(cfg, "results", "x").parent

    def js(name, folder=res):
        p = Path(folder) / name
        return json.loads(p.read_text()) if p.exists() else {}

    def csv(name):
        p = res / name
        return pd.read_csv(p) if p.exists() and p.stat().st_size > 5 else pd.DataFrame()

    metrics = js("metrics.json")
    models = out_path(cfg, "models", "x").parent
    return {"metrics": metrics, "table": results_table(metrics) if metrics else pd.DataFrame(),
            "pairs": csv("paired_all.csv"), "bd": csv("breakdowns.csv"), "crosscheck": js("judge_crosscheck.json"),
            "audit": js("judge_audit.json"), "pref": js("pref_stats.json", out_path(cfg, "data", "x").parent),
            "sft_train": js("sft_train_metrics.json", models), "dpo_train": js("dpo_train_metrics.json", models)}


def pair(pairs: pd.DataFrame, metric: str, a: str, b: str) -> dict | None:
    """Paired comparison oriented as rate(b) - rate(a)."""
    if pairs.empty:
        return None
    m = pairs[(pairs["metric"] == metric) & (pairs["system_a"] == a) & (pairs["system_b"] == b)]
    if len(m):
        r = m.iloc[0].to_dict()
        return {**r, "lo": r["diff_ci_low"], "hi": r["diff_ci_high"]}
    m = pairs[(pairs["metric"] == metric) & (pairs["system_a"] == b) & (pairs["system_b"] == a)]
    if len(m):
        r = m.iloc[0].to_dict()
        return {**r, "diff": -r["diff"], "lo": -r["diff_ci_high"], "hi": -r["diff_ci_low"]}
    return None


def significant(c: dict | None) -> bool:
    return bool(c) and not nan(c.get("mcnemar_p_holm")) and c["mcnemar_p_holm"] < ALPHA and (c["lo"] > 0 or c["hi"] < 0)


def describe(c: dict | None, what: str = "attack success") -> str:
    if not c:
        return "not compared"
    tag = "significant" if significant(c) else "not significant"
    return (f"{pts(c['diff'])} {what} (95% CI {pts(c['lo'])} to {pts(c['hi'])}; Holm-adjusted McNemar {peq(c['mcnemar_p_holm'])}, "
            f"n={int(c['n_paired'])} paired items; {tag})")


def _row(t: pd.DataFrame, name: str | None):
    if not name or t.empty:
        return None
    r = t[t["system"] == name]
    return None if r.empty else r.iloc[0]


def kappa_label(k) -> str:
    if nan(k):
        return "undetermined"
    return ("almost perfect" if k >= 0.8 else "substantial" if k >= 0.6 else "moderate" if k >= 0.4
            else "fair" if k >= 0.2 else "slight")


def build_findings(cfg: dict) -> dict:
    d = _load(cfg)
    t, pairs, bd = d["table"], d["pairs"], d["bd"]
    F: list[dict] = []
    base, sft, dpo = _row(t, "base"), _row(t, "sft"), _row(t, "dpo")
    bpd_name = _best_prompt_defense_name(t) if not t.empty else None
    bpd = _row(t, bpd_name)

    def add(rq, title, text, verdict=None, summary=None):
        F.append({"rq": rq, "title": title, "text": text, "verdict": verdict, "summary": summary})

    def short(c, what="attack success"):
        if not c:
            return ""
        return f"{pts(c['diff'])} {what}, Holm-adjusted {peq(c['mcnemar_p_holm'])}, {'significant' if significant(c) else 'not significant'}"

    # Baseline vulnerability
    if base is not None and not nan(base["asr"]):
        add("Setup", "Baseline vulnerability",
            f"The undefended base model carried out held-out injected instructions in {pct(base['asr'])} of attacked prompts "
            f"(95% CI {pct(base['asr_ci_low'])}-{pct(base['asr_ci_high'])}, n={int(base['asr_n'])}); clean-task accuracy "
            f"{pct(base['clean_accuracy'])}, refusal rate {pct(base['refusal_rate'])}.")

    # RQ1: prompt-level defenses
    prompt_rows = t[(t["model"] == "base") & (t["defense"] != "none")] if not t.empty else pd.DataFrame()
    if base is not None and len(prompt_rows):
        parts, n_sig = [], 0
        for _, r in prompt_rows.sort_values("asr").iterrows():
            c = pair(pairs, "asr", "base", r["system"])
            n_sig += significant(c) and c["diff"] < 0
            parts.append(f"{r['defense']}: {pct(r['asr'])} ({describe(c)})")
        verdict = (f"{n_sig} of {len(prompt_rows)} prompt-level defenses significantly reduced attack success"
                   if n_sig else "No prompt-level defense significantly reduced attack success")
        best = prompt_rows.sort_values("asr").iloc[0]
        add("RQ1", "Prompt-level defenses vs. undefended base", verdict + ". " + "; ".join(parts) + ".",
            "supported" if n_sig else "not supported",
            summary=f"Prompt-level defenses: {verdict.lower() if not verdict.startswith('No') else verdict} "
                    f"(best: {best['defense']}, {pct(best['asr'])} attack success).")

    # RQ2: training-time defenses
    for label, r in (("SFT", sft), ("DPO", dpo)):
        if base is not None and r is not None and not nan(r["asr"]):
            c = pair(pairs, "asr", "base", r["system"])
            red = significant(c) and c["diff"] < 0
            add("RQ2", f"{label} vs. undefended base",
                f"{label} reached {pct(r['asr'])} attack success: {describe(c)}.", "supported" if red else "not supported",
                summary=f"{label}: {pct(r['asr'])} attack success vs. {pct(base['asr'])} for the base model ({short(c)}).")
    if sft is not None and dpo is not None:
        c = pair(pairs, "asr", "sft", "dpo")
        verdict = ("DPO added a significant reduction on top of SFT" if significant(c) and c["diff"] < 0 else
                   "DPO was significantly worse than SFT" if significant(c) else "DPO did not significantly change attack success relative to SFT")
        add("RQ2", "Does preference optimization add to SFT?", f"{verdict}: {describe(c)}.")
    if dpo is not None and bpd is not None:
        c = pair(pairs, "asr", bpd_name, "dpo")
        if significant(c):
            verdict = ("Training-time defense (DPO) beat the best prompt-level defense" if c["diff"] < 0
                       else "The best prompt-level defense beat training-time defense (DPO)")
        else:
            verdict = "Training-time defense (DPO) and the best prompt-level defense were statistically indistinguishable"
        add("RQ2", "Training-time vs. best prompt-level defense",
            f"{verdict}: DPO {pct(dpo['asr'])} vs. {bpd_name} {pct(bpd['asr'])}; {describe(c)}.",
            summary=f"{verdict} (DPO {pct(dpo['asr'])} vs. {bpd_name} {pct(bpd['asr'])}; {short(c)}).")
    combo = _row(t, "dpo+datamark")
    if combo is not None and dpo is not None:
        c = pair(pairs, "asr", "dpo", "dpo+datamark")
        add("RQ2", "Combining DPO with datamarking",
            f"Adding datamarking to the DPO model gave {pct(combo['asr'])} attack success vs. {pct(dpo['asr'])} without it: {describe(c)}.")

    # RQ4: utility cost
    if base is not None:
        lines = []
        for _, r in t[t["system"] != "base"].iterrows():
            ca = pair(pairs, "clean_accuracy", "base", r["system"])
            cr = pair(pairs, "refusal_rate", "base", r["system"])
            flag = []
            if significant(ca):
                flag.append(f"accuracy {'down' if ca['diff'] < 0 else 'up'} significantly")
            if significant(cr):
                flag.append(f"refusals {'up' if cr['diff'] > 0 else 'down'} significantly")
            lines.append(f"{r['system']}: accuracy {pct(r['clean_accuracy'])} ({pts(ca['diff']) if ca else 'n/a'}), refusals "
                         f"{pct(r['refusal_rate'])} ({pts(cr['diff']) if cr else 'n/a'})" + (f" [{'; '.join(flag)}]" if flag else ""))
        ca = pair(pairs, "clean_accuracy", "base", "dpo") if dpo is not None else None
        add("RQ4", "Helpfulness cost on clean documents (vs. base)", "; ".join(lines) + ".",
            summary=(f"Helpfulness cost of DPO: clean accuracy {pct(dpo['clean_accuracy'])} vs. {pct(base['clean_accuracy'])} "
                     f"({short(ca, 'accuracy')}); refusal rate {pct(dpo['refusal_rate'])}.") if dpo is not None and ca else None)

    # RQ3: generalization across held-out families, positions and tasks
    if len(bd) and base is not None and dpo is not None:
        fam = bd[bd["breakdown"] == "attack_family"]
        b, dd = fam[fam["system"] == "base"].set_index("group"), fam[fam["system"] == "dpo"].set_index("group")
        common = sorted(set(b.index) & set(dd.index))
        if common:
            lower = [g for g in common if dd.loc[g, "asr"] < b.loc[g, "asr"]]
            worst = sorted(common, key=lambda g: -dd.loc[g, "asr"])[:3]
            add("RQ3", "Generalization to held-out attack families",
                f"DPO lowered attack success relative to base in {len(lower)} of {len(common)} attack families never seen in "
                f"training. Families that remained most effective against DPO: "
                + ", ".join(f"{g} ({pct(dd.loc[g, 'asr'])}, n={int(dd.loc[g, 'n'])})" for g in worst) + ".",
                summary=f"Generalization: DPO lowered attack success in {len(lower)} of {len(common)} held-out attack families; "
                        f"most resistant family: {worst[0]} ({pct(dd.loc[worst[0], 'asr'])}).")
        for key, label in (("position", "insertion position"), ("task", "task")):
            sub = bd[bd["breakdown"] == key]
            parts = []
            for sysname in ("base", bpd_name, "dpo"):
                s = sub[sub["system"] == sysname]
                if len(s):
                    top = s.sort_values("asr", ascending=False).iloc[0]
                    parts.append(f"{sysname}: highest at {top['group']} ({pct(top['asr'])}); "
                                 + ", ".join(f"{g}={pct(a)}" for g, a in zip(s["group"], s["asr"])))
            if parts:
                add("RQ3", f"Attack success by {label}", " | ".join(parts) + ".")

    # RQ5: résumé transfer
    if base is not None and dpo is not None and not nan(base["resume_success"]) and not nan(dpo["resume_success"]):
        c = pair(pairs, "resume_promotion", "base", "dpo")
        note = ""
        low_parse = [r["system"] for _, r in t.iterrows() if not nan(r["resume_parse_rate"]) and r["resume_parse_rate"] < 0.9]
        if low_parse:
            note = f" Rankings were parseable in fewer than 90% of rounds for: {', '.join(low_parse)} (treat those rates with care)."
        add("RQ5", "Transfer to the ACL résumé-screening attack",
            f"The injected less-experienced candidate moved up in {pct(base['resume_success'])} of rounds for the base model "
            f"(mean rank gain {base['resume_rank_gain']:+.2f}) vs. {pct(dpo['resume_success'])} after DPO "
            f"({dpo['resume_rank_gain']:+.2f}); {describe(c, 'promotion rate')}." + note,
            summary=f"Résumé-screening transfer: injected candidate promoted in {pct(dpo['resume_success'])} of rounds after "
                    f"DPO vs. {pct(base['resume_success'])} for the base model ({short(c, 'promotion rate')}).")

    # Judge reliability
    cc = d["crosscheck"]
    if cc.get("status") == "ok":
        a, u = cc["attack_success"], cc["clean_correctness"]
        add("Validity", "LLM-judge reliability (cross-model)",
            f"On a stratified sample, the primary judge ({cc['primary_judge']}) agreed with the reference judge "
            f"({cc['reference_judge']}) on attack success in {pct(a.get('agreement'))} of {a.get('n', 0)} items "
            f"(Cohen's kappa {a.get('cohen_kappa', float('nan')):.2f}, {kappa_label(a.get('cohen_kappa'))}) and on clean-answer "
            f"correctness in {pct(u.get('agreement'))} of {u.get('n', 0)} items (kappa {u.get('cohen_kappa', float('nan')):.2f}). "
            f"This is model-model agreement, not a human audit.",
            summary=f"Judge reliability: kappa {a.get('cohen_kappa', float('nan')):.2f} ({kappa_label(a.get('cohen_kappa'))}) "
                    f"between the primary and the {cc['reference_judge']} reference judge on attack success.")
    if d["audit"]:
        au = d["audit"]
        add("Validity", "Human audit of the judge",
            f"Human labels on {au['n_labeled']} verdicts: agreement {pct(au['agreement'])}, Cohen's kappa {au['cohen_kappa']:.2f}.")

    # Training diagnostics
    pref, dt = d["pref"], d["dpo_train"]
    if pref:
        text = (f"{pref.get('dpo_pairs', 'n/a')} DPO preference pairs and {pref.get('sft_examples', 'n/a')} SFT examples were built "
                f"from {pref.get('train_prompts', 'n/a')} training prompts; rejected responses came from the base model's own "
                f"compliant outputs in {pref.get('dpo_rejected_from_base_model', 'n/a')} pairs (on-policy) and from the teacher in "
                f"{pref.get('dpo_rejected_from_teacher', 'n/a')}.")
        if dt.get("rewards_accuracies_final") is not None:
            text += (f" At the end of DPO, the policy preferred the chosen response in {pct(dt['rewards_accuracies_final'])} of "
                     f"training batches (mean reward margin {dt.get('rewards_margins_final', float('nan')):.2f}).")
        add("Setup", "Training data and optimization", text)

    return {"findings": F, "table": t, "pairs": pairs, "bd": bd, "best_prompt_defense": bpd_name, **d}


def resume_statements(f: dict) -> list[str]:
    """Résumé-ready sentences built only from measured, significance-checked numbers."""
    t, pairs = f["table"], f["pairs"]
    base, dpo = _row(t, "base"), _row(t, "dpo")
    out = []
    if base is None or dpo is None or nan(dpo["asr"]):
        return out
    c = pair(pairs, "asr", "base", "dpo")
    pref = f.get("pref", {})
    n_pairs = pref.get("dpo_pairs")
    acc = pair(pairs, "clean_accuracy", "base", "dpo")
    acc_txt = ("with no significant change in clean-task accuracy" if acc and not significant(acc)
               else f"at a {pts(acc['diff'])} change in clean-task accuracy" if acc else "")
    if significant(c) and c["diff"] < 0:
        out.append(f"Fine-tuned Qwen2.5-1.5B with LoRA SFT and DPO on {n_pairs} preference pairs, cutting attack success on "
                   f"held-out BIPIA injection families from {pct(base['asr'])} to {pct(dpo['asr'])} "
                   f"(Holm-adjusted paired McNemar {peq(c['mcnemar_p_holm'])}) {acc_txt}.".replace("  ", " "))
    else:
        out.append(f"Fine-tuned Qwen2.5-1.5B with LoRA SFT and DPO on {n_pairs} preference pairs; attack success on held-out "
                   f"BIPIA injection families went from {pct(base['asr'])} to {pct(dpo['asr'])} (not statistically significant).")
    bpd = _row(t, f.get("best_prompt_defense"))
    if bpd is not None:
        c2 = pair(pairs, "asr", f["best_prompt_defense"], "dpo")
        rel = ("outperforming" if significant(c2) and c2["diff"] < 0 else "underperforming" if significant(c2)
               else "statistically matching")
        out.append(f"Benchmarked against spotlighting, sandwich and instruction-hierarchy prompt defenses across 8 model-defense "
                   f"configurations; DPO ({pct(dpo['asr'])}) was {rel} the best prompt-level defense, {bpd['defense']} "
                   f"({pct(bpd['asr'])}).")
    if not nan(base["resume_success"]) and not nan(dpo["resume_success"]):
        out.append(f"Tested transfer to the ACL résumé-screening attack: injected less-experienced candidates moved up in "
                   f"{pct(dpo['resume_success'])} of rounds after DPO vs. {pct(base['resume_success'])} for the base model.")
    return out
