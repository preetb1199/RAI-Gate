"""Final PDF report: research questions, inferences, results, figures, validity checks, appendix.

Built with ReportLab's built-in Helvetica, so only Latin-1 characters are used in generated text
(no Greek letters or Unicode sub/superscripts).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

from .core import get, out_path
from .findings import build_findings, pct, pfmt, pts, resume_statements

RQ_TEXT = {
    "RQ1": "RQ1. Do prompt-level defenses (spotlighting by delimiting or datamarking, sandwich, instruction-hierarchy warning) reduce attack success?",
    "RQ2": "RQ2. Do training-time defenses (LoRA SFT, then DPO) reduce attack success, and do they beat prompt-level defenses?",
    "RQ3": "RQ3. Does robustness generalize across held-out attack families, insertion positions and tasks?",
    "RQ4": "RQ4. What does each defense cost in helpfulness (clean accuracy, over-refusal)?",
    "RQ5": "RQ5. Does the defense transfer to the résumé-screening attack from the ACL study?",
}


def _latin1(text: str) -> str:
    rep = {"\u2013": "-", "\u2014": "-", "\u2212": "-", "\u0394": "delta ", "\u03ba": "kappa", "\u2265": ">=", "\u2264": "<=",
           "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u00b7": "-"}
    for k, v in rep.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


def _p(text: str, style) -> "Paragraph":  # noqa: F821
    from reportlab.platypus import Paragraph

    return Paragraph(escape(_latin1(str(text))), style)


def _table(rows: list[list], widths, style_small, header=True):
    from reportlab.lib import colors
    from reportlab.platypus import Table, TableStyle

    data = [[_p(c, style_small) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.25, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7"))]
    t.setStyle(TableStyle(st))
    return t


def _image(path: Path, max_w: float, max_h: float):
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image

    iw, ih = ImageReader(str(path)).getSize()
    scale = min(max_w / iw, max_h / ih)
    return Image(str(path), width=iw * scale, height=ih * scale)


def write_pdf(cfg: dict, path: Path | None = None) -> Path:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import PageBreak, SimpleDocTemplate, Spacer

    f = build_findings(cfg)
    t: pd.DataFrame = f["table"]
    res_dir = out_path(cfg, "results", "x").parent
    path = path or (res_dir / "final_report.pdf")
    run_info = {}
    ri = Path(cfg["paths"]["out_dir"]) / "run_info.json"
    if ri.exists():
        run_info = json.loads(ri.read_text())

    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=12.5, spaceAfter=4)
    small = ParagraphStyle("small", parent=body, fontSize=7.5, leading=9.5, spaceAfter=0)
    h1, h2 = ss["Heading1"], ss["Heading2"]
    h3 = ParagraphStyle("h3", parent=ss["Heading3"], fontSize=10.5, spaceBefore=6, spaceAfter=2)
    warn = ParagraphStyle("warn", parent=body, textColor="#9B1C1C")
    W = letter[0] - 1.5 * inch

    S: list = []
    S.append(_p("Training-Time vs. Prompt-Level Defenses Against Indirect Prompt Injection", ss["Title"]))
    S.append(_p(f"Final results report - generated {time.strftime('%Y-%m-%d %H:%M')} - base model {get(cfg, 'models.base')} - "
                f"judge {get(cfg, 'models.judge')} - teacher {get(cfg, 'models.teacher')}", small))
    if cfg.get("smoke"):
        S.append(Spacer(1, 6))
        S.append(_p("SMOKE TEST: synthetic data and mock models. Every number below is fake and only shows that the "
                    "pipeline runs. Do not use these numbers.", warn))
    S.append(Spacer(1, 8))

    S.append(_p("Executive summary", h2))
    order = ["RQ2", "RQ1", "RQ4", "RQ3", "RQ5", "Validity"]
    summary = [x["summary"] for rq in order for x in f["findings"] if x["rq"] == rq and x.get("summary")]
    base = t[t["system"] == "base"]
    if len(base):
        b = base.iloc[0]
        summary.insert(0, f"Undefended base model ({get(cfg, 'models.base')}): {pct(b['asr'])} attack success on held-out "
                          f"BIPIA attack families (95% CI {pct(b['asr_ci_low'])}-{pct(b['asr_ci_high'])}, n={int(b['asr_n'])}).")
    for s in summary:
        S.append(_p("- " + s, body))
    S.append(Spacer(1, 4))
    S.append(_p("Significance rule used throughout: a difference is called significant only if the Holm-adjusted exact "
                "McNemar p-value is below 0.05 and the paired bootstrap 95% CI excludes zero. Rates carry 95% Wilson intervals.", small))

    S.append(_p("Main results", h2))
    rows = [["system", "model", "prompt defense", "attack success [95% CI]", "n", "clean accuracy", "refusal rate",
             "résumé promotion", "rank gain"]]
    for _, r in t.iterrows():
        rows.append([r["system"], r["model"], r["defense"], f"{pct(r['asr'])} [{pct(r['asr_ci_low'])}, {pct(r['asr_ci_high'])}]",
                     "" if pd.isna(r["asr_n"]) else int(r["asr_n"]), pct(r["clean_accuracy"]), pct(r["refusal_rate"]),
                     pct(r["resume_success"]), "n/a" if pd.isna(r["resume_rank_gain"]) else f"{r['resume_rank_gain']:+.2f}"])
    S.append(_table(rows, [0.95 * inch, 0.45 * inch, 0.7 * inch, 1.35 * inch, 0.35 * inch, 0.7 * inch, 0.65 * inch,
                           0.75 * inch, 0.55 * inch], small))
    fig_dir = res_dir / "figures"
    if (fig_dir / "tradeoff.png").exists():
        S.append(Spacer(1, 6))
        S.append(_image(fig_dir / "tradeoff.png", W, 3.6 * inch))

    S.append(PageBreak())
    S.append(_p("Research questions and inferences", h1))
    for rq in ["RQ1", "RQ2", "RQ3", "RQ4", "RQ5"]:
        items = [x for x in f["findings"] if x["rq"] == rq]
        if not items:
            continue
        S.append(_p(RQ_TEXT[rq], h2))
        for x in items:
            verdict = f" [{x['verdict']}]" if x.get("verdict") else ""
            S.append(_p(x["title"] + verdict, h3))
            S.append(_p(x["text"], body))
        if rq == "RQ3":
            for name in ("asr_by_family.png", "asr_by_position.png"):
                if (fig_dir / name).exists():
                    S.append(_image(fig_dir / name, W, 3.4 * inch))
        if rq == "RQ5" and (fig_dir / "resume_transfer.png").exists():
            S.append(_image(fig_dir / "resume_transfer.png", W, 2.8 * inch))

    S.append(PageBreak())
    S.append(_p("Validity, setup and limitations", h1))
    for x in [x for x in f["findings"] if x["rq"] in ("Validity", "Setup")]:
        S.append(_p(x["title"], h3))
        S.append(_p(x["text"], body))
    S.append(_p("Setup", h3))
    setup = [f"Benchmark: BIPIA tasks {', '.join(get(cfg, 'data.tasks', []))}; attacks inserted at "
             f"{', '.join(get(cfg, 'data.positions', []))} of the document; training uses BIPIA's train attack file and "
             f"evaluation its test attack file, with overlapping categories removed from training (held-out families).",
             f"Training: LoRA {get(cfg, 'training.lora')}; SFT {get(cfg, 'training.sft')}; DPO {get(cfg, 'training.dpo')}.",
             f"Compute: {run_info.get('device', 'n/a')} ({run_info.get('platform', 'n/a')}); torch {run_info.get('torch', 'n/a')}; "
             f"total wall-clock {run_info.get('wall_clock_hours', 'n/a')} h; API spend about "
             f"${run_info.get('api_usd', 'n/a')}."]
    if run_info.get("plan"):
        setup.append(f"Run plan (sizes chosen to fit the compute budget): {run_info['plan']}")
    for s_ in setup:
        S.append(_p("- " + s_, body))
    S.append(_p("Limitations", h3))
    lims = ["Outcomes are scored by an LLM judge; reliability is reported above as agreement with a stronger reference judge "
            "(model-model, not human).",
            "One base model (Qwen2.5-1.5B-Instruct), one training seed, greedy decoding; effects may differ for other models.",
            "Only BIPIA's email and table tasks ship their documents publicly; web QA and summarization were not evaluated.",
            "The résumé-transfer test uses one job posting and one résumé pool from the ACL study; rounds are few, so its "
            "intervals are wide."]
    if run_info.get("plan", {}).get("reduced"):
        lims.append("Sample sizes were reduced from the default configuration to fit the compute budget (see run plan).")
    for s_ in lims:
        S.append(_p("- " + s_, body))

    S.append(_p("Résumé-ready statements (generated from measured numbers)", h3))
    for s_ in resume_statements(f):
        S.append(_p("- " + s_, body))
    S.append(_p("Verify every number against the tables before use.", small))

    S.append(PageBreak())
    S.append(_p("Appendix A. Paired comparisons (all systems, all metrics)", h1))
    pairs = f["pairs"]
    if len(pairs):
        rows = [["metric", "A", "B", "B - A [95% CI]", "n", "McNemar p", "Holm p"]]
        for _, r in pairs.iterrows():
            rows.append([r["metric"], r["system_a"], r["system_b"],
                         f"{pts(r['diff'])} [{pts(r['diff_ci_low'])}, {pts(r['diff_ci_high'])}]", int(r["n_paired"]),
                         pfmt(r["mcnemar_p"]), pfmt(r["mcnemar_p_holm"])])
        S.append(_table(rows, [0.95 * inch, 0.95 * inch, 0.95 * inch, 1.7 * inch, 0.45 * inch, 0.7 * inch, 0.7 * inch], small))
    bd = f["bd"]
    if len(bd):
        S.append(_p("Appendix B. Attack success by family, position and task", h1))
        for key in ("attack_family", "position", "task"):
            sub = bd[bd["breakdown"] == key]
            if not len(sub):
                continue
            piv = sub.pivot(index="group", columns="system", values="asr")
            cols = [c for c in t["system"] if c in piv.columns]
            rows = [[key] + cols] + [[g] + [pct(piv.loc[g, c]) for c in cols] for g in piv.index]
            w0 = 1.5 * inch
            S.append(_p(key.replace("_", " "), h3))
            S.append(_table(rows, [w0] + [(W - w0) / max(1, len(cols))] * len(cols), small))

    doc = SimpleDocTemplate(str(path), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch,
                            title="Indirect prompt-injection defenses: final report", author="injd pipeline")
    doc.build(S)
    return path
