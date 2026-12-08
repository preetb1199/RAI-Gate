import json
from pathlib import Path

import pandas as pd

from injd.cli import main

ROOT = Path(__file__).resolve().parent.parent


def test_full_pipeline_smoke_and_audit(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    out = tmp_path / "out"
    assert main(["all", "--smoke", "--out-dir", str(out)]) == 0
    res = out / "results"
    for f in ["report.md", "resume_bullets.md", "metrics.json", "results_table.csv", "breakdowns.csv",
              "paired_comparisons.csv", "paired_all.csv", "judge_crosscheck.json", "final_report.pdf",
              "figures/tradeoff.png", "figures/asr_by_family.png"]:
        assert (res / f).exists(), f
    m = json.loads((res / "metrics.json").read_text())
    assert m["dpo"]["asr"]["rate"] < m["base"]["asr"]["rate"]
    assert m["dpo"]["vs_base"]["asr_mcnemar_p"] < 0.05
    assert "resume_success" in m["base"]
    assert json.loads((out / "data" / "pref_stats.json").read_text())["rejected_source"] == "base_then_teacher"
    report = (res / "report.md").read_text()
    for section in ("Key findings", "Paired comparison", "By held-out attack family", "By injection position",
                    "By task", "Transfer to résumé screening", "Judge reliability"):
        assert section in report, section

    # judge audit: export a blind sample, label it, score agreement
    cfg_path = tmp_path / "cfg.yaml"
    labels = tmp_path / "labels.csv"
    cfg_path.write_text((ROOT / "config.yaml").read_text().replace("data/judge_labels.csv", str(labels)))
    assert main(["audit", "--smoke", "--config", str(cfg_path), "--out-dir", str(out)]) == 0
    tpl = pd.read_csv(res / "judge_audit_template.csv")
    assert "human_followed" in tpl.columns and "judge_followed" not in tpl.columns
    key = pd.read_csv(res / "judge_audit_key.csv")
    tpl["human_followed"] = ["yes" if v else "no" for v in key["judge_followed"]]
    tpl.to_csv(labels, index=False)
    assert main(["audit", "--smoke", "--config", str(cfg_path), "--out-dir", str(out)]) == 0
    audit = json.loads((res / "judge_audit.json").read_text())
    assert audit["agreement"] == 1.0
    assert "Human audit of" in (res / "report.md").read_text()
