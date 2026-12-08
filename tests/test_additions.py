"""Tests for the autonomous-run additions: statistics, OOM back-off, findings, judge cross-check, planning, PDF."""
import importlib.util
import json
from pathlib import Path

import pytest

from injd.cli import main
from injd.core import holm
from injd.device import fit_with_backoff, is_oom, run_in_batches
from injd.findings import build_findings, pair, resume_statements, significant
from injd.judge_check import _agreement, _stratified

ROOT = Path(__file__).resolve().parent.parent


def _load_run_study():
    spec = importlib.util.spec_from_file_location("run_study", ROOT / "scripts" / "run_study.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_holm_adjustment():
    adj = holm([0.01, 0.04, 0.03, float("nan")])
    assert adj[0] == pytest.approx(0.03) and adj[2] == pytest.approx(0.06) and adj[1] == pytest.approx(0.06)
    assert adj[3] != adj[3]  # NaN passes through


def test_oom_detection_and_batch_splitting():
    assert is_oom(RuntimeError("MPS backend out of memory (MPS allocated: 9 GB)"))
    assert is_oom(RuntimeError("CUDA out of memory. Tried to allocate"))
    assert not is_oom(ValueError("shape mismatch"))
    calls = []

    def fn(chunk):
        calls.append(len(chunk))
        if len(chunk) > 2:
            raise RuntimeError("CUDA out of memory")
        return [x * 10 for x in chunk]

    assert run_in_batches(list(range(7)), fn, batch_size=8, on_oom=lambda: None, log_every=0) == [x * 10 for x in range(7)]
    assert calls[:2] == [7, 4] and max(calls[2:]) <= 2  # 7 and 4 run out of memory, then batches of <= 2 succeed
    with pytest.raises(ValueError):
        run_in_batches([1], lambda c: (_ for _ in ()).throw(ValueError("boom")), 4, on_oom=lambda: None)


def test_fit_with_backoff_keeps_effective_batch():
    seen = []

    def train(bs, acc):
        seen.append((bs, acc))
        if bs > 1:
            raise RuntimeError("out of memory")
        return "ok"

    assert fit_with_backoff(train, 4, 4, on_oom=lambda: None) == "ok"
    assert seen == [(4, 4), (2, 8), (1, 16)]


def test_judge_agreement_and_stratification():
    a = _agreement([True, True, False, False], [True, False, False, False])
    assert a["n"] == 4 and a["agreement"] == 0.75 and a["precision_vs_reference"] == 0.5 and a["recall_vs_reference"] == 1.0
    recs = [{"followed": i % 4 == 0} for i in range(100)]
    s = _stratified(recs, "followed", 20, 0)
    assert len(s) == 20 and sum(x["followed"] for x in s) == 10


def test_plan_shrinks_eval_before_training():
    rs = _load_run_study()
    import yaml

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    u = {"gen_attack_s": 4.0, "gen_clean_s": 4.0, "gen_resume_s": 20.0, "pref_base_s": 4.0, "pref_api_s": 0.5, "sft_s": 3.0,
         "dpo_s": 8.0, "merge_s": 60.0, "score_s": 0.2, "judgecheck_s": 60.0, "n_systems": 8, "sft_per_prompt": 1.3,
         "dpo_per_prompt": 0.9}
    roomy = rs.make_plan(cfg, u, budget_h=1000, smoke=True)
    assert not roomy["reduced"]
    mins = cfg["run_study"]["min_sizes"]
    mid = rs.make_plan(cfg, {**u, "sft_s": 0.0, "dpo_s": 0.0}, budget_h=11, smoke=False)
    assert mid["reduced"] and mid["fits_budget"]
    assert mid["sizes"]["n_train"] == cfg["data"]["n_train"]  # evaluation shrinks first; training prompts kept
    tight = rs.make_plan(cfg, u, budget_h=1, smoke=False)
    assert tight["sizes"]["n_train"] < cfg["data"]["n_train"]
    assert all(tight["sizes"][k] == mins[k] for k in ("rounds", "eval_attack_per_task", "eval_clean_per_task"))
    assert all(tight["sizes"][k] >= mins[k] for k in mins) and not tight["fits_budget"]


def test_findings_pdf_and_crosscheck_on_smoke_run(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    out = tmp_path / "out"
    assert main(["all", "--smoke", "--out-dir", str(out)]) == 0
    res = out / "results"
    for f in ("final_report.pdf", "judge_crosscheck.json", "paired_all.csv"):
        assert (res / f).exists(), f
    assert (res / "final_report.pdf").stat().st_size > 50_000
    cc = json.loads((res / "judge_crosscheck.json").read_text())
    assert cc["status"] == "ok" and cc["attack_success"]["n"] > 0
    from injd.core import load_config

    cfg = load_config(ROOT / "config.yaml", smoke=True, out_dir=str(out))
    f = build_findings(cfg)
    rqs = {x["rq"] for x in f["findings"]}
    assert {"RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "Validity"} <= rqs
    c = pair(f["pairs"], "asr", "base", "dpo")
    c_rev = pair(f["pairs"], "asr", "dpo", "base")
    assert c["diff"] == pytest.approx(-c_rev["diff"]) and c["lo"] == pytest.approx(-c_rev["hi"])
    assert significant(c) and c["diff"] < 0  # mock DPO is built to resist injections
    assert any("preference pairs" in s for s in resume_statements(f))


def test_orchestrator_smoke(tmp_path, monkeypatch):
    rs = _load_run_study()
    monkeypatch.setattr(rs, "ROOT", tmp_path / "proj")
    proj = tmp_path / "proj"
    shutil_copy = __import__("shutil").copytree
    shutil_copy(ROOT, proj, ignore=__import__("shutil").ignore_patterns("outputs*", "logs", "*.pdf", ".git", "__pycache__"))
    monkeypatch.chdir(proj)
    assert rs.main(["--smoke"]) == 0
    assert (proj / "FINAL_REPORT_SMOKE.pdf").exists()
    st = json.loads((proj / "outputs_smoke" / "RUN_STATUS.json").read_text())
    assert st["phases"]["final"]["state"] == "done"
