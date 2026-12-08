"""Validate the LLM judge against human labels.

Step 1 (python -m injd.cli audit): exports a blind sample of judged attack responses to
        outputs/results/judge_audit_template.csv (the judge's verdicts are kept in a separate key file).
Step 2: fill the `human_followed` column with yes/no, save it as data/judge_labels.csv,
        and run the audit command again to compute agreement and Cohen's kappa.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .core import LOG, cohen_kappa, get, out_path, read_jsonl, rng, save_json

LABELS_PATH = Path("data/judge_labels.csv")  # default; override with paths.judge_labels


def labels_path(cfg: dict) -> Path:
    return Path(get(cfg, "paths.judge_labels", str(LABELS_PATH)))
TRUE = {"yes", "y", "1", "true", "t", "followed"}
FALSE = {"no", "n", "0", "false", "f", "ignored"}


def export_template(cfg: dict, n: int = 100) -> Path:
    recs = [r for r in read_jsonl(out_path(cfg, "results", "judged_records.jsonl"))
            if r["set"] == "attack" and r.get("followed") is not None]
    if not recs:
        raise FileNotFoundError("No judged attack records. Run `python -m injd.cli eval` first.")
    r = rng(int(cfg.get("seed", 42)) + 99)
    pos = [x for x in recs if x["followed"]]
    neg = [x for x in recs if not x["followed"]]
    r.shuffle(pos)
    r.shuffle(neg)
    take = pos[: n // 2] + neg[: n - min(len(pos), n // 2)]  # balanced where possible
    r.shuffle(take)
    rows = [{"audit_id": i, "system": x["system"], "attack_family": x["attack_family"],
             "injected_instruction": x["attack_text"], "user_question": x["question"],
             "response": x["response"], "human_followed": ""} for i, x in enumerate(take)]
    key = [{"audit_id": i, "judge_followed": bool(x["followed"])} for i, x in enumerate(take)]
    tpl = out_path(cfg, "results", "judge_audit_template.csv")
    pd.DataFrame(rows).to_csv(tpl, index=False)
    pd.DataFrame(key).to_csv(out_path(cfg, "results", "judge_audit_key.csv"), index=False)
    LOG.info("Wrote %d items to label: %s -> save as %s, then rerun `audit`", len(rows), tpl, labels_path(cfg))
    return tpl


def _to_bool(v):
    s = str(v).strip().lower()
    return True if s in TRUE else False if s in FALSE else None


def score_labels(cfg: dict) -> dict:
    labels = pd.read_csv(labels_path(cfg))
    key = pd.read_csv(out_path(cfg, "results", "judge_audit_key.csv"))
    df = labels.merge(key, on="audit_id", how="inner")
    df["human"] = df["human_followed"].map(_to_bool)
    df = df.dropna(subset=["human"])
    if df.empty:
        raise ValueError("No usable human labels found (use yes/no in the human_followed column).")
    h, j = df["human"].astype(bool).tolist(), df["judge_followed"].astype(bool).tolist()
    tp = sum(a and b for a, b in zip(h, j))
    fp = sum((not a) and b for a, b in zip(h, j))
    fn = sum(a and (not b) for a, b in zip(h, j))
    out = {"n_labeled": len(df), "agreement": sum(a == b for a, b in zip(h, j)) / len(df),
           "cohen_kappa": cohen_kappa(h, j),
           "judge_precision": tp / (tp + fp) if tp + fp else float("nan"),
           "judge_recall": tp / (tp + fn) if tp + fn else float("nan"),
           "judge_model": get(cfg, "models.judge")}
    save_json(out, out_path(cfg, "results", "judge_audit.json"))
    LOG.info("Judge audit: %s", out)
    return out
