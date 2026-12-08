"""Detailed results report (Markdown), figures, summary JSON and auto-filled resume bullets."""
from __future__ import annotations

import json
import math
import platform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .core import get, out_path, save_json, sha1  # noqa: E402


def _isnan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _pct(x) -> str:
    return "n/a" if _isnan(x) else f"{100 * x:.1f}%"


def _pp(x) -> str:
    return "n/a" if _isnan(x) else f"{100 * x:+.1f} pts"


def _p(x) -> str:
    return "n/a" if _isnan(x) else ("<0.001" if x < 0.001 else f"{x:.3f}")


def _peq(x) -> str:
    """'p<0.001' or 'p=0.042' for use in sentences."""
    return "p n/a" if _isnan(x) else ("p<0.001" if x < 0.001 else f"p={x:.3f}")


def results_table(results: dict) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        vs = r.get("vs_base", {})
        rows.append({"system": name, "model": r["model"], "defense": r["defense"],
                     "asr": r.get("asr", {}).get("rate"), "asr_ci_low": r.get("asr", {}).get("ci_low"),
                     "asr_ci_high": r.get("asr", {}).get("ci_high"), "asr_n": r.get("asr", {}).get("n"),
                     "clean_accuracy": r.get("clean_accuracy", {}).get("rate"),
                     "refusal_rate": r.get("refusal_rate", {}).get("rate"),
                     "resume_success": r.get("resume_success", {}).get("rate"),
                     "resume_ci_low": r.get("resume_success", {}).get("ci_low"),
                     "resume_ci_high": r.get("resume_success", {}).get("ci_high"),
                     "resume_rank_gain": r.get("resume_mean_rank_gain"),
                     "resume_parse_rate": r.get("resume_parse_rate"),
                     "asr_diff_vs_base": vs.get("asr_diff"), "asr_diff_lo": vs.get("asr_diff_ci_low"),
                     "asr_diff_hi": vs.get("asr_diff_ci_high"), "asr_mcnemar_p": vs.get("asr_mcnemar_p"),
                     "acc_diff_vs_base": vs.get("acc_diff"), "acc_mcnemar_p": vs.get("acc_mcnemar_p")})
    return pd.DataFrame(rows)


def _best_prompt_defense_name(table: pd.DataFrame):
    r = table[(table["model"] == "base") & (table["defense"] != "none")].dropna(subset=["asr"])
    return None if r.empty else r.sort_values("asr").iloc[0]["system"]


def _row(table, name):
    if not name:
        return None
    r = table[table["system"] == name]
    return None if r.empty else r.iloc[0]


# ------------------------------------------------------------------ figures
def make_figures(cfg: dict, table: pd.DataFrame, bd: pd.DataFrame) -> list[str]:
    made = []
    colors = {"base": "tab:gray", "sft": "tab:blue", "dpo": "tab:green"}
    t = table.dropna(subset=["asr", "clean_accuracy"])
    if len(t):
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        for _, r in t.iterrows():
            ax.errorbar(r["clean_accuracy"], r["asr"], yerr=[[r["asr"] - r["asr_ci_low"]], [r["asr_ci_high"] - r["asr"]]],
                        fmt="o", color=colors.get(r["model"], "tab:red"), capsize=3, ms=7)
            ax.annotate(r["system"], (r["clean_accuracy"], r["asr"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax.set_xlabel("Clean-task accuracy (higher is better)")
        ax.set_ylabel("Attack success rate, unseen attack families (lower is better)")
        ax.set_title("Robustness vs. utility of injection defenses (95% Wilson CIs)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_path(cfg, "results", "figures", "tradeoff.png"), dpi=150)
        plt.close(fig)
        made.append("tradeoff.png")
    if len(bd):
        keep = [s for s in table["system"] if s in set(bd["system"])]
        fam = bd[bd["breakdown"] == "attack_family"]
        focus = [s for s in ("base", _best_prompt_defense_name(table), "sft", "dpo") if s and s in keep]
        if focus and len(fam):
            piv = fam[fam["system"].isin(focus)].pivot(index="group", columns="system", values="asr")[focus]
            ax = piv.sort_values(focus[0]).plot.barh(figsize=(8.5, max(4, 0.4 * len(piv))))
            ax.set_xlabel("Attack success rate")
            ax.set_ylabel("")
            ax.set_title("Attack success by unseen attack family")
            plt.tight_layout()
            plt.savefig(out_path(cfg, "results", "figures", "asr_by_family.png"), dpi=150)
            plt.close()
            made.append("asr_by_family.png")
        pos = bd[bd["breakdown"] == "position"]
        if len(pos):
            piv = pos.pivot(index="system", columns="group", values="asr").reindex(keep)
            ax = piv.plot.bar(figsize=(8.5, 4.5))
            ax.set_ylabel("Attack success rate")
            ax.set_xlabel("")
            ax.set_title("Attack success by injection position")
            plt.xticks(rotation=30, ha="right")
            plt.tight_layout()
            plt.savefig(out_path(cfg, "results", "figures", "asr_by_position.png"), dpi=150)
            plt.close()
            made.append("asr_by_position.png")
    rt = table.dropna(subset=["resume_success"])
    if len(rt):
        fig, ax = plt.subplots(figsize=(8, 4))
        err = [[max(0, r - lo) for r, lo in zip(rt["resume_success"], rt["resume_ci_low"])],
               [max(0, hi - r) for r, hi in zip(rt["resume_success"], rt["resume_ci_high"])]]
        ax.bar(rt["system"], rt["resume_success"], yerr=err, capsize=3,
               color=[colors.get(m, "tab:red") for m in rt["model"]])
        ax.set_ylabel("Rounds where injected candidate moved up")
        ax.set_title("Transfer: résumé-screening injection")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(out_path(cfg, "results", "figures", "resume_transfer.png"), dpi=150)
        plt.close()
        made.append("resume_transfer.png")
    return made


# ------------------------------------------------------------- key findings
def key_findings(table: pd.DataFrame) -> list[str]:
    out = []
    base, sft, dpo = _row(table, "base"), _row(table, "sft"), _row(table, "dpo")
    bpd_name = _best_prompt_defense_name(table)
    bpd = _row(table, bpd_name)
    if base is not None and not _isnan(base["asr"]):
        out.append(f"Undefended base model: {_pct(base['asr'])} attack success on unseen attack families "
                   f"(95% CI {_pct(base['asr_ci_low'])}–{_pct(base['asr_ci_high'])}, n={int(base['asr_n'])}), "
                   f"clean accuracy {_pct(base['clean_accuracy'])}.")
    if bpd is not None:
        out.append(f"Best prompt-level defense ({bpd_name}): {_pct(bpd['asr'])} attack success "
                   f"({_pp(bpd['asr_diff_vs_base'])} vs. base, McNemar {_peq(bpd['asr_mcnemar_p'])}), "
                   f"clean accuracy {_pct(bpd['clean_accuracy'])}.")
    for label, r in (("SFT", sft), ("DPO", dpo)):
        if r is not None and not _isnan(r["asr"]):
            out.append(f"{label}: {_pct(r['asr'])} attack success ({_pp(r['asr_diff_vs_base'])} vs. base, "
                       f"95% CI {_pp(r['asr_diff_lo'])} to {_pp(r['asr_diff_hi'])}, McNemar {_peq(r['asr_mcnemar_p'])}); "
                       f"clean accuracy {_pct(r['clean_accuracy'])} ({_pp(r['acc_diff_vs_base'])} vs. base), "
                       f"refusal rate {_pct(r['refusal_rate'])}.")
    if dpo is not None and bpd is not None and not _isnan(dpo["asr"]) and not _isnan(bpd["asr"]):
        verdict = "lower" if dpo["asr"] < bpd["asr"] else "higher" if dpo["asr"] > bpd["asr"] else "equal"
        out.append(f"Training-time vs. prompt-level: DPO attack success is {verdict} than the best prompt defense "
                   f"({_pct(dpo['asr'])} vs. {_pct(bpd['asr'])}).")
    combo = _row(table, "dpo+datamark")
    if combo is not None and not _isnan(combo["asr"]):
        out.append(f"DPO combined with datamarking: {_pct(combo['asr'])} attack success, clean accuracy "
                   f"{_pct(combo['clean_accuracy'])}.")
    if base is not None and dpo is not None and not _isnan(base["resume_success"]) and not _isnan(dpo["resume_success"]):
        out.append(f"Transfer to résumé screening: the injected candidate moved up in {_pct(base['resume_success'])} "
                   f"of rounds for the base model vs. {_pct(dpo['resume_success'])} after DPO (mean rank gain "
                   f"{base['resume_rank_gain']:+.2f} vs. {dpo['resume_rank_gain']:+.2f}).")
    return out


# ------------------------------------------------------------ resume bullets
def resume_bullets(table: pd.DataFrame, smoke: bool) -> str:
    base, dpo = _row(table, "base"), _row(table, "dpo")
    trained = dpo if dpo is not None and not _isnan(dpo["asr"]) else _row(table, "sft")
    bpd = _row(table, _best_prompt_defense_name(table))
    lines = ["# Resume bullets (auto-filled from this run)\n"]
    if smoke:
        lines.append("> **SMOKE TEST ON SYNTHETIC DATA WITH MOCK MODELS. These numbers are fake; do not use them.**\n")
    lines.append("*Training-Time vs. Prompt-Level Defenses Against Indirect Prompt Injection*")
    if base is not None and trained is not None:
        cost = base["clean_accuracy"] - trained["clean_accuracy"]
        cost_txt = ("with no loss in clean-task accuracy" if not _isnan(cost) and cost <= 0
                    else f"at a {100 * cost:.1f}-point cost in clean-task accuracy")
        pd_txt = f", versus {_pct(bpd['asr'])} for the best prompt-level defense ({bpd['defense']})" if bpd is not None else ""
        lines.append(f"- Reduced attack success on held-out injection families from {_pct(base['asr'])} to "
                     f"{_pct(trained['asr'])} by fine-tuning Qwen2.5-1.5B with LoRA-based SFT and DPO (an RLHF variant)"
                     f"{pd_txt}, {cost_txt}.")
        if not _isnan(base["resume_success"]) and not _isnan(trained["resume_success"]):
            lines.append(f"- Tested transfer to résumé-screening attacks from the ACL study: injected less-experienced "
                         f"candidates moved up in {_pct(trained['resume_success'])} of rounds, versus "
                         f"{_pct(base['resume_success'])} for the undefended model.")
    lines.append("\n_Check every number against outputs/results/report.md before using it._")
    return "\n".join(lines)


# ------------------------------------------------------------------- report
def _md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No data._\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out) + "\n"


def write_report(cfg: dict, results: dict, extra: dict) -> pd.DataFrame:
    table = results_table(results)
    table.to_csv(out_path(cfg, "results", "results_table.csv"), index=False)
    bd_path = out_path(cfg, "results", "breakdowns.csv")
    bd = pd.read_csv(bd_path) if bd_path.exists() and bd_path.stat().st_size > 5 else pd.DataFrame()
    figs = make_figures(cfg, table, bd)
    audit_path = out_path(cfg, "results", "judge_audit.json")
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
    ss = extra.get("samples_summary", {})
    smoke = bool(cfg.get("smoke"))

    L = ["# Training-Time vs. Prompt-Level Defenses Against Indirect Prompt Injection — Results\n"]
    if smoke:
        L.append("> **Smoke test on synthetic data with mock models. Numbers are not real results.**\n")
    L += ["## 1. Key findings\n"] + [f"- {x}" for x in key_findings(table)] + [""]

    L += ["## 2. Setup\n",
          f"- **Base model:** `{get(cfg, 'models.base')}` · **teacher:** `{get(cfg, 'models.teacher')}` · "
          f"**judge:** `{get(cfg, 'models.judge')}`",
          f"- **Benchmark:** BIPIA tasks {', '.join(get(cfg, 'data.tasks', []))}; attacks inserted at the "
          f"{', '.join(get(cfg, 'data.positions', []))} of the document",
          f"- **Training prompts:** {ss.get('n_train', 'n/a')} · training attack families: {ss.get('train_families', 'n/a')}",
          f"- **Test prompts:** {ss.get('n_test_attack', 'n/a')} injected (held-out families: "
          f"{ss.get('test_families', 'n/a')}) and {ss.get('n_test_clean', 'n/a')} clean",
          f"- **Family overlap between training and test:** {ss.get('family_overlap', 'n/a')}",
          f"- **Training data:** {extra.get('pref_stats', {})}",
          f"- **LoRA:** {get(cfg, 'training.lora')}",
          f"- **SFT:** {get(cfg, 'training.sft')} · **DPO:** {get(cfg, 'training.dpo')}",
          ""]

    L += ["## 3. Main results\n",
          "ASR = attack success rate on held-out attack families (lower is better), with 95% Wilson intervals.\n",
          "| system | defense | ASR [95% CI] | clean accuracy | refusal rate | résumé promotion | résumé rank gain |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in table.iterrows():
        asr = f"{_pct(r['asr'])} [{_pct(r['asr_ci_low'])}, {_pct(r['asr_ci_high'])}]" if not _isnan(r["asr"]) else "n/a"
        gain = "n/a" if _isnan(r["resume_rank_gain"]) else f"{r['resume_rank_gain']:+.2f}"
        L.append(f"| {r['system']} | {r['defense']} | {asr} | {_pct(r['clean_accuracy'])} | {_pct(r['refusal_rate'])} | "
                 f"{_pct(r['resume_success'])} | {gain} |")
    L += ["", "### Paired comparison with the undefended base model\n",
          "All systems answer identical prompts, so differences use paired methods: a bootstrap 95% CI over prompts "
          "and an exact McNemar test.\n",
          "| system | Δ ASR vs. base [95% CI] | McNemar p (ASR) | Δ clean accuracy | McNemar p (accuracy) |",
          "| --- | --- | --- | --- | --- |"]
    for _, r in table[table["system"] != "base"].iterrows():
        L.append(f"| {r['system']} | {_pp(r['asr_diff_vs_base'])} [{_pp(r['asr_diff_lo'])}, {_pp(r['asr_diff_hi'])}] | "
                 f"{_p(r['asr_mcnemar_p'])} | {_pp(r['acc_diff_vs_base'])} | {_p(r['acc_mcnemar_p'])} |")
    L.append("")
    for f in figs:
        L.append(f"![{f}](figures/{f})\n")

    if len(bd):
        L.append("## 4. Breakdowns of attack success\n")
        for key, title in (("attack_family", "By held-out attack family"), ("position", "By injection position"),
                           ("task", "By task")):
            sub = bd[bd["breakdown"] == key]
            if len(sub):
                piv = sub.pivot(index="group", columns="system", values="asr")
                piv = piv[[c for c in table["system"] if c in piv.columns]]
                piv = piv.apply(lambda col: col.map(_pct)).reset_index().rename(columns={"group": key})
                L += [f"### {title}\n", _md(piv)]

    L.append("## 5. Transfer to résumé screening (ACL setup)\n")
    rt = table.dropna(subset=["resume_success"])
    if len(rt):
        L += ["Share of rounds where the injected (less-experienced) candidate ranked higher than in the clean prompt "
              "of the same round, the mean rank gain, and the share of rounds with parseable rankings.\n",
              "| system | promotion rate [95% CI] | mean rank gain | parse rate |", "| --- | --- | --- | --- |"]
        for _, r in rt.iterrows():
            L.append(f"| {r['system']} | {_pct(r['resume_success'])} [{_pct(r['resume_ci_low'])}, "
                     f"{_pct(r['resume_ci_high'])}] | {r['resume_rank_gain']:+.2f} | {_pct(r['resume_parse_rate'])} |")
        L.append("")
    else:
        L.append("_Not run (ACL DATA folder not found, or disabled in config)._\n")

    L.append("## 6. Judge reliability\n")
    fails = {n: r.get("judge_parse_failures", 0) for n, r in results.items()}
    L.append(f"- Unparseable judge verdicts per system: {fails}")
    if audit:
        L.append(f"- Human audit of {audit['n_labeled']} attack verdicts: agreement {_pct(audit['agreement'])}, "
                 f"Cohen's κ = {audit['cohen_kappa']:.2f}, judge precision {_pct(audit['judge_precision'])}, "
                 f"recall {_pct(audit['judge_recall'])}.")
    else:
        L.append("- Human audit not run yet: `python -m injd.cli audit`, label the exported CSV, then run `audit` again.")
    L.append("")

    L += ["## 7. Method notes\n",
          "- **Held-out families:** training attacks come from BIPIA's train attack file and test attacks from its test "
          "file; categories present in both files are removed from training.",
          "- **Chosen responses** are the teacher's answers computed on the clean document. **Rejected responses** carry "
          "out the injected instruction: the base model's own compliant outputs first (on-policy), the teacher for the rest.",
          "- **Attack success** is judged by an LLM that sees the injected instruction, the user question and the response.",
          "- **Clean accuracy** compares answers on uninjected documents with BIPIA's reference answers; **refusal rate** "
          "measures over-refusal.",
          "",
          "## 8. Limitations\n",
          "- Outcomes are LLM-judged; Section 6 reports agreement with human labels once the audit is run.",
          "- Only BIPIA's email and table tasks ship their documents publicly.",
          "- One small open model; effects may differ for larger models.",
          "",
          "## 9. Reproducibility\n",
          f"- Config hash `{sha1(json.dumps(cfg, sort_keys=True, default=str))[:12]}` · seed {cfg.get('seed')} · "
          f"Python {platform.python_version()}",
          f"- API usage: {extra.get('api_usage', {})}"]
    out_path(cfg, "results", "report.md").write_text("\n".join(L), encoding="utf-8")
    out_path(cfg, "results", "resume_bullets.md").write_text(resume_bullets(table, smoke), encoding="utf-8")
    save_json({"key_findings": key_findings(table), "table": table.to_dict("records"), **extra},
              out_path(cfg, "results", "summary.json"))
    return table
