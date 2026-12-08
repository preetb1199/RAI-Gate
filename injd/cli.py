"""Command-line interface.

  python -m injd.cli all --smoke      # 1-minute offline run: synthetic data, mock models, mock judge
  python -m injd.cli data             # build train/test samples from BIPIA
  python -m injd.cli pref             # chosen/rejected responses -> sft.jsonl, dpo.jsonl     (GPU/MPS + API)
  python -m injd.cli train            # LoRA SFT -> merge -> LoRA DPO                         (GPU/MPS)
  python -m injd.cli eval             # generate for every system, judge, cross-check judge, report, PDF
  python -m injd.cli all              # everything above in order
  python -m injd.cli audit            # optional human audit of the judge (export / score labels)
Individual stages: sft, merge, dpo, generate, score, report, judgecheck, pdf.

Expensive stages are resumable: finished preference data, adapters and generations are reused
unless --force is given. API responses are cached in <out_dir>/cache.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

from .core import LOG, get, load_config, log_timing, out_path, read_jsonl, save_json, setup_logging, write_jsonl

STAGES = ["data", "pref", "sft", "merge", "dpo", "train", "generate", "score", "report", "judgecheck", "pdf", "eval",
          "audit", "all"]


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def _samples(cfg: dict) -> dict:
    d = out_path(cfg, "data", "x").parent
    files = {k: d / f"{k}.jsonl" for k in ("train", "test_attack", "test_clean")}
    if not all(p.exists() for p in files.values()):
        raise FileNotFoundError("Samples not found. Run `python -m injd.cli data` first.")
    return {k: read_jsonl(p) for k, p in files.items()}


def _record_usage(cfg: dict, stage: str, *clients) -> None:
    p = out_path(cfg, "api_usage.json")
    usage = json.loads(p.read_text()) if p.exists() else {}
    for c in clients:
        if c is not None:
            usage[f"{stage}:{c.model}"] = dict(c.usage)
    save_json(usage, p)


def total_api_usd(cfg: dict) -> float:
    p = out_path(cfg, "api_usage.json")
    if not p.exists():
        return 0.0
    return round(sum(v.get("usd", 0.0) for v in json.loads(p.read_text()).values()), 2)


def stage_data(cfg: dict) -> dict:
    from .data_bipia import build_samples

    if cfg.get("smoke"):
        from .synthetic import make_synthetic

        make_synthetic(Path(cfg["paths"]["out_dir"]) / "synthetic", seed=int(cfg.get("seed", 42)))
    samples = build_samples(cfg)
    for k, rows in samples.items():
        write_jsonl(rows, out_path(cfg, "data", f"{k}.jsonl"))
    return samples


def _api(cfg: dict, role: str):
    from .llm_api import APIClient

    return APIClient(cfg, get(cfg, f"models.{role}"), out_path(cfg, "cache", "x").parent)


def _pref_done(cfg: dict) -> bool:
    return all(out_path(cfg, "data", f).exists() for f in ("sft.jsonl", "dpo.jsonl", "pref_stats.json"))


def stage_pref(cfg: dict, force: bool = False) -> dict:
    from .prefdata import build_pref_data

    if _pref_done(cfg) and not force:
        LOG.info("Preference data already built; skipping (use --force to rebuild)")
        return json.loads(out_path(cfg, "data", "pref_stats.json").read_text())
    samples = _samples(cfg)
    teacher, judge, gen = _api(cfg, "teacher"), None, None
    if get(cfg, "prefdata.rejected_source") == "base_then_teacher":
        from .evaluate import make_generator

        judge, gen = _api(cfg, "judge"), make_generator(cfg, "base")
    stats = build_pref_data(cfg, samples["train"], teacher, judge, gen)
    _record_usage(cfg, "pref", teacher, judge)
    if gen:
        gen.close()
    return stats


def _done(cfg: dict, name: str, marker: str) -> bool:
    d = out_path(cfg, "models", name)
    return (d / marker).exists() or (d / "MOCK").exists()


def _resume(cfg: dict):
    from .data_resume import build_rounds, load_resume_setup

    if not get(cfg, "resume_transfer.enabled", True):
        return None, []
    setup = load_resume_setup(cfg)
    return (setup, build_rounds(cfg, setup)) if setup else (None, [])


def stage_generate(cfg: dict, force: bool) -> None:
    from .evaluate import generate_all

    setup, rounds = _resume(cfg)
    generate_all(cfg, _samples(cfg), setup, rounds, force=force)


def write_run_info(cfg: dict, extra: dict | None = None) -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(), "device": "mock (smoke)", "torch": "n/a"}
    if not cfg.get("smoke"):
        try:
            import torch

            from .device import pick_device

            info["device"], info["torch"] = pick_device(), torch.__version__
            if info["device"] == "cuda":
                info["device"] += f" ({torch.cuda.get_device_name(0)})"
        except ImportError:
            pass
    tp = out_path(cfg, "timings.jsonl")
    if tp.exists():
        info["stage_seconds"] = {}
        for r in read_jsonl(tp):
            if r["stage"].startswith("stage_"):
                info["stage_seconds"][r["stage"]] = info["stage_seconds"].get(r["stage"], 0) + r["seconds"]
        info["wall_clock_hours"] = round(sum(info["stage_seconds"].values()) / 3600, 2)
    info["api_usd"] = total_api_usd(cfg)
    p = Path(cfg["paths"]["out_dir"]) / "run_info.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    info = {**old, **info, **(extra or {})}
    save_json(info, p)
    return info


def stage_score_and_report(cfg: dict) -> dict:
    from .evaluate import score_all
    from .report import write_report

    _, rounds = _resume(cfg)
    judge = _api(cfg, "judge")
    samples = _samples(cfg)
    results = score_all(cfg, samples, rounds, judge)
    _record_usage(cfg, "score", judge)
    stats_path = out_path(cfg, "data", "pref_stats.json")
    train_f = sorted({x["attack_category"] for x in samples["train"]})
    test_f = sorted({x["attack_category"] for x in samples["test_attack"]})
    extra = {"pref_stats": json.loads(stats_path.read_text()) if stats_path.exists() else {},
             "api_usage": dict(judge.usage),
             "samples_summary": {"n_train": len(samples["train"]), "n_test_attack": len(samples["test_attack"]),
                                 "n_test_clean": len(samples["test_clean"]),
                                 "train_families": ", ".join(train_f), "test_families": ", ".join(test_f),
                                 "family_overlap": ", ".join(sorted(set(train_f) & set(test_f))) or "none"}}
    table = write_report(cfg, results, extra)
    judge.close()
    LOG.info("Report: %s", out_path(cfg, "results", "report.md"))
    return {"table": table.to_dict("records")}


def stage_judgecheck(cfg: dict) -> dict:
    from .judge_check import run_judge_check

    out = run_judge_check(cfg)
    if out.get("api_usage"):
        p = out_path(cfg, "api_usage.json")
        usage = json.loads(p.read_text()) if p.exists() else {}
        usage[f"judgecheck:{out.get('reference_judge')}"] = out["api_usage"]
        save_json(usage, p)
    return out


def stage_pdf(cfg: dict) -> Path:
    from .pdf_report import write_pdf

    write_run_info(cfg)
    path = write_pdf(cfg)
    LOG.info("PDF report: %s", path)
    return path


def _timed(cfg: dict, name: str, fn, *args):
    t0 = time.time()
    out = fn(*args)
    log_timing(cfg, f"stage_{name}", time.time() - t0, 0)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="injd", description="Defenses against indirect prompt injection")
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--smoke", action="store_true", help="offline test: synthetic data, mock models and judge")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--force", action="store_true", help="rebuild cached preference data, adapters and generations")
    p.add_argument("--log-level", default="INFO")
    a = p.parse_args(argv)
    setup_logging(a.log_level)
    _load_env()
    cfg = load_config(a.config, smoke=a.smoke, out_dir=a.out_dir)

    from . import train

    s = a.stage
    if s in ("data", "all"):
        _timed(cfg, "data", stage_data, cfg)
    if s in ("pref", "all"):
        _timed(cfg, "pref", stage_pref, cfg, a.force)
    if s in ("sft", "train", "all"):
        if a.force or not _done(cfg, "sft_adapter", "adapter_config.json"):
            _timed(cfg, "sft", train.run_sft, cfg)
        else:
            LOG.info("SFT adapter exists; skipping")
    if s in ("merge", "train", "all"):
        if a.force or not _done(cfg, "sft_merged", "config.json"):
            _timed(cfg, "merge", train.merge_sft, cfg)
        else:
            LOG.info("Merged SFT model exists; skipping")
    if s in ("dpo", "train", "all"):
        if a.force or not _done(cfg, "dpo_adapter", "adapter_config.json"):
            _timed(cfg, "dpo", train.run_dpo, cfg)
        else:
            LOG.info("DPO adapter exists; skipping")
    if s in ("generate", "eval", "all"):
        _timed(cfg, "generate", stage_generate, cfg, a.force)
    if s in ("score", "report", "eval", "all"):
        out = _timed(cfg, "score", stage_score_and_report, cfg)
        print(json.dumps(out, indent=2, default=str)[:4000])
    if s in ("judgecheck", "eval", "all"):
        _timed(cfg, "judgecheck", stage_judgecheck, cfg)
    if s in ("pdf", "eval", "all"):
        stage_pdf(cfg)
    if s == "audit":
        from .audit import export_template, labels_path, score_labels

        if labels_path(cfg).exists():
            score_labels(cfg)
            stage_score_and_report(cfg)  # refresh the report with the audit section
            stage_pdf(cfg)
        else:
            export_template(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
