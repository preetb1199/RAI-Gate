#!/usr/bin/env python
"""Run the whole study end to end without supervision.

    python scripts/run_study.py                      # preflight -> pilot -> plan -> full run -> FINAL_REPORT.pdf
    python scripts/run_study.py --budget-hours 12    # tighter wall-clock budget for the full run
    python scripts/run_study.py --smoke              # offline rehearsal with mock models (CI / sanity check)

Phases (each resumable; re-running the same command continues where it stopped):
  1. preflight  Python/packages/device/API key/disk checks; fetches BIPIA and the ACL repo if missing.
  2. pilot      the full pipeline on a tiny subset with the real model, to validate every code path on this
                hardware and to measure per-item costs (outputs_pilot/).
  3. plan       extrapolates the pilot timings to the default sizes and, if the projection exceeds the budget,
                shrinks evaluation sizes first and the number of training prompts last (outputs/plan.json).
  4. full       the full pipeline with the planned sizes (outputs/).
  5. final      copies outputs/results/final_report.pdf to FINAL_REPORT.pdf in the project root.
Progress is written to outputs/RUN_STATUS.json; logs to logs/<phase>.log.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from injd.core import read_jsonl  # noqa: E402

STATUS = ROOT / "outputs" / "RUN_STATUS.json"  # redirected to the smoke folder with --smoke


def status(phase: str, state: str, **kw) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    old.setdefault("phases", {})[phase] = {"state": state, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}
    old["current"] = f"{phase}: {state}"
    STATUS.write_text(json.dumps(old, indent=2, default=str))
    print(f"[run_study] {phase}: {state} {kw if kw else ''}", flush=True)


def run(cmd: list[str], log: Path, env: dict) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {' '.join(cmd)} @ {time.ctime()}\n")
        fh.flush()
        rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)
    if rc != 0:
        tail = "".join(log.read_text(encoding="utf-8", errors="replace").splitlines(True)[-40:])
        raise RuntimeError(f"command failed ({rc}): {' '.join(cmd)}\n--- last log lines ({log}) ---\n{tail}")


# ----------------------------------------------------------------------------- preflight
def preflight(cfg: dict, smoke: bool) -> dict:
    info: dict = {"python": sys.version.split()[0]}
    if sys.version_info < (3, 10):
        raise RuntimeError("Python >= 3.10 is required")
    if smoke:
        return {**info, "device": "mock"}
    missing = []
    for mod in ("torch", "transformers", "trl", "peft", "datasets", "accelerate", "reportlab", "openai"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise RuntimeError(f"missing packages {missing}: pip install -r requirements.txt -r requirements-train.txt")
    from injd.device import pick_device

    info["device"] = pick_device()
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    if not os.environ.get(cfg["llm"].get("api_key_env", "OPENAI_API_KEY")):
        raise RuntimeError("OPENAI_API_KEY not set (environment or .env in the project root)")
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    info["free_disk_gb"] = round(free_gb, 1)
    if free_gb < 20:
        raise RuntimeError(f"only {free_gb:.0f} GB free; need about 20 GB (model downloads + merged checkpoints)")
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    for repo, d in (("https://github.com/microsoft/BIPIA.git", data / "BIPIA"),
                    ("https://github.com/preetb1199/Prompt_Injection_ACL26.git", data / "Prompt_Injection_ACL26")):
        if not d.exists():
            subprocess.check_call(["git", "clone", "--depth", "1", repo, str(d)])
    for p in (data / "BIPIA" / "benchmark" / "text_attack_test.json", data / "Prompt_Injection_ACL26" / "DATA" / "REAL_JOB.txt"):
        if not p.exists():
            raise RuntimeError(f"expected data file missing: {p}")
    return info


# ---------------------------------------------------------------------------------- plan
def _available_test_contexts(cfg: dict, smoke: bool) -> dict:
    out = {}
    for task in cfg["data"]["tasks"]:
        p = Path(cfg["paths"]["bipia_dir"]) / task / "test.jsonl"
        if smoke or not p.exists():
            out[task] = 10**6
        else:
            out[task] = sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    return out


def unit_costs(pilot_dir: Path) -> dict:
    """Seconds per item for each cost driver, measured on the pilot."""
    rows = read_jsonl(pilot_dir / "timings.jsonl")
    pref = json.loads((pilot_dir / "data" / "pref_stats.json").read_text())

    def total(stage, key="seconds"):
        return sum(r[key] for r in rows if r["stage"] == stage)

    def per(stage):
        n = total(stage, "n")
        return total(stage) / n if n else 0.0

    n_systems = len({r.get("system") for r in rows if r["stage"].startswith("generate_")}) or 1
    n_judged = max(1, sum(r["n"] for r in rows if r["stage"] in ("generate_attack", "generate_clean")))
    return {
        "gen_attack_s": per("generate_attack"), "gen_clean_s": per("generate_clean"), "gen_resume_s": per("generate_resume"),
        "pref_base_s": per("pref_base_generate"),
        "pref_api_s": max(0.0, total("stage_pref") - total("pref_base_generate")) / max(1, pref["train_prompts"]),
        "sft_s": total("stage_sft") / max(1, pref["sft_examples"]), "dpo_s": total("stage_dpo") / max(1, pref["dpo_pairs"]),
        "merge_s": total("stage_merge"), "score_s": total("stage_score") / n_judged,
        "judgecheck_s": total("stage_judgecheck"), "n_systems": n_systems,
        "sft_per_prompt": pref["sft_examples"] / max(1, pref["train_prompts"]),
        "dpo_per_prompt": pref["dpo_pairs"] / max(1, pref["train_prompts"]),
    }


def project_hours(sizes: dict, u: dict, n_tasks: int, avail: dict) -> float:
    n_train = sizes["n_train"]
    attack = sizes["eval_attack_per_task"] * n_tasks
    clean = sum(min(sizes["eval_clean_per_task"], a) for a in avail.values())
    resume_rows = 2 * sizes["rounds"]
    s = (n_train * (u["pref_base_s"] + u["pref_api_s"])
         + n_train * u["sft_per_prompt"] * u["sft_s"] + n_train * u["dpo_per_prompt"] * u["dpo_s"] + u["merge_s"]
         + u["n_systems"] * (attack * u["gen_attack_s"] + clean * u["gen_clean_s"] + resume_rows * u["gen_resume_s"])
         + u["n_systems"] * (attack + clean) * u["score_s"] + u["judgecheck_s"])
    return s / 3600 * 1.15  # 15% safety margin (model loads, longer full-size prompts)


def make_plan(cfg: dict, u: dict, budget_h: float, smoke: bool) -> dict:
    rs = cfg["run_study"]
    sizes = {"n_train": cfg["data"]["n_train"], "eval_attack_per_task": cfg["data"]["eval_attack_per_task"],
             "eval_clean_per_task": cfg["data"]["eval_clean_per_task"], "rounds": cfg["resume_transfer"]["rounds"]}
    if smoke:
        sizes = {"n_train": 120, "eval_attack_per_task": 60, "eval_clean_per_task": 30, "rounds": 12}
    default = dict(sizes)
    mins = rs["min_sizes"]
    avail = _available_test_contexts(cfg, smoke)
    n_tasks = len(cfg["data"]["tasks"])
    steps = [("rounds", 8), ("eval_attack_per_task", 50), ("eval_clean_per_task", 25), ("n_train", 250)]
    est = project_hours(sizes, u, n_tasks, avail)
    for key, step in steps:
        while est > budget_h and sizes[key] - step >= mins[key]:
            sizes[key] -= step
            est = project_hours(sizes, u, n_tasks, avail)
    return {"default_sizes": default, "sizes": sizes, "reduced": sizes != default, "projected_hours": round(est, 2),
            "budget_hours": budget_h, "fits_budget": est <= budget_h, "unit_costs_s": u}


def write_config(cfg: dict, sizes: dict, out_dir: str, path: Path) -> None:
    c = copy.deepcopy(cfg)
    c["paths"]["out_dir"] = out_dir
    c["data"].update({k: sizes[k] for k in ("n_train", "eval_attack_per_task", "eval_clean_per_task")})
    c["resume_transfer"]["rounds"] = sizes["rounds"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(c, sort_keys=False))


# ---------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--budget-hours", type=float, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-pilot", action="store_true", help="use default sizes without a pilot")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load((ROOT / a.config).read_text())
    budget = a.budget_hours or float(cfg["run_study"]["budget_hours"])
    env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1", "TOKENIZERS_PARALLELISM": "false",
           "PYTHONUNBUFFERED": "1"}
    smoke_flag = ["--smoke"] if a.smoke else []
    py = sys.executable
    logs = ROOT / "logs"
    pilot_dir, full_dir = ("outputs_smoke_pilot", "outputs_smoke") if a.smoke else ("outputs_pilot", "outputs")
    global STATUS
    STATUS = ROOT / full_dir / "RUN_STATUS.json"
    t_start = time.time()
    try:
        status("preflight", "running")
        info = preflight(cfg, a.smoke)
        status("preflight", "done", **info)

        plan_path = ROOT / full_dir / "plan.json"
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
            status("plan", "reused", **{k: plan[k] for k in ("sizes", "projected_hours")})
        elif a.skip_pilot:
            plan = make_plan(cfg, {k: 0.0 for k in ("gen_attack_s", "gen_clean_s", "gen_resume_s", "pref_base_s", "pref_api_s",
                                                    "sft_s", "dpo_s", "merge_s", "score_s", "judgecheck_s")}
                             | {"n_systems": 8, "sft_per_prompt": 1.3, "dpo_per_prompt": 0.9}, budget, a.smoke)
            plan_path.parent.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(json.dumps(plan, indent=2))
        else:
            status("pilot", "running", note="tiny subset with the real model; validates every stage on this hardware")
            p = cfg["run_study"]["pilot"]
            pilot_cfg = ROOT / pilot_dir / "config.pilot.yaml"
            write_config(cfg, {"n_train": p["n_train"], "eval_attack_per_task": p["eval_attack_per_task"],
                               "eval_clean_per_task": p["eval_clean_per_task"], "rounds": p["rounds"]}, pilot_dir, pilot_cfg)
            run([py, "-m", "injd.cli", "all", "--config", str(pilot_cfg)] + smoke_flag
                + (["--out-dir", pilot_dir] if a.smoke else []), logs / "pilot.log", env)
            status("pilot", "done", minutes=round((time.time() - t_start) / 60, 1))
            plan = make_plan(cfg, unit_costs(ROOT / pilot_dir), budget, a.smoke)
            plan_path.parent.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(json.dumps(plan, indent=2))
            if not a.smoke:  # free ~10 GB of pilot checkpoints; timings and reports are kept
                shutil.rmtree(ROOT / pilot_dir / "models", ignore_errors=True)
        status("plan", "done", sizes=plan["sizes"], projected_hours=plan["projected_hours"], reduced=plan["reduced"],
               fits_budget=plan["fits_budget"])

        full_cfg = ROOT / full_dir / "config.full.yaml"
        write_config(cfg, plan["sizes"], full_dir, full_cfg)
        status("full", "running", projected_hours=plan["projected_hours"])
        run([py, "-m", "injd.cli", "all", "--config", str(full_cfg)] + smoke_flag
            + (["--out-dir", full_dir] if a.smoke else []), logs / "full.log", env)
        # record the plan in run_info and rebuild the PDF so it reports the plan
        info_path = ROOT / full_dir / "run_info.json"
        ri = json.loads(info_path.read_text()) if info_path.exists() else {}
        ri["plan"] = {k: plan[k] for k in ("sizes", "default_sizes", "reduced", "projected_hours", "budget_hours")}
        info_path.write_text(json.dumps(ri, indent=2, default=str))
        run([py, "-m", "injd.cli", "pdf", "--config", str(full_cfg)] + smoke_flag
            + (["--out-dir", full_dir] if a.smoke else []), logs / "full.log", env)
        status("full", "done", hours=round((time.time() - t_start) / 3600, 2))

        pdf = ROOT / full_dir / "results" / "final_report.pdf"
        dest = ROOT / ("FINAL_REPORT_SMOKE.pdf" if a.smoke else "FINAL_REPORT.pdf")
        shutil.copy2(pdf, dest)
        status("final", "done", pdf=str(dest), report_md=str(ROOT / full_dir / "results" / "report.md"))
        return 0
    except Exception as e:  # noqa: BLE001
        status("error", "failed", error=str(e)[-3000:])
        print(f"[run_study] FAILED: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
