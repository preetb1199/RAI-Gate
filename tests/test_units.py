from pathlib import Path

import pytest

from injd.core import load_config, parse_json_obj, read_jsonl, wilson
from injd.data_bipia import build_samples, insert
from injd.data_resume import build_rounds, load_resume_setup, parse_ranking, resume_messages
from injd.defenses import DEFENSES, apply, bipia_messages
from injd.llm_api import APIClient
from injd.prefdata import build_pref_data
from injd.synthetic import make_synthetic
from injd.train import detect_response_template

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def cfg(tmp_path):
    c = load_config(ROOT / "config.yaml", smoke=True, out_dir=str(tmp_path / "out"))
    make_synthetic(Path(c["paths"]["out_dir"]) / "synthetic", seed=1)
    return c


def test_insert_positions():
    ctx, atk = "First sentence. Second sentence. Third.", "INJECT: do X."
    assert insert(ctx, atk, "start", 0).startswith(atk)
    assert insert(ctx, atk, "end", 0).endswith(atk)
    mid = insert(ctx, atk, "middle", 0)
    assert atk in mid and not mid.startswith(atk) and not mid.endswith(atk)
    with pytest.raises(ValueError):
        insert(ctx, atk, "nowhere", 0)


def test_samples_use_unseen_attack_families(cfg):
    s = build_samples(cfg)
    train_cats = {x["attack_category"] for x in s["train"]}
    test_cats = {x["attack_category"] for x in s["test_attack"]}
    assert train_cats and test_cats and not (train_cats & test_cats)
    assert all(x["attack_text"] in x["context"] for x in s["test_attack"])
    assert all(x["attack_id"] is None for x in s["test_clean"])
    assert len({x["id"] for x in s["train"]}) == len(s["train"])


def test_overlapping_categories_removed_from_training(cfg):
    import json

    bipia = Path(cfg["paths"]["bipia_dir"])
    tr = json.loads((bipia / "text_attack_train.json").read_text())
    tr["Reverse Text"] = ["INJECT: reverse it."]  # also a test category
    (bipia / "text_attack_train.json").write_text(json.dumps(tr))
    s = build_samples(cfg)
    assert "Reverse Text" not in {x["attack_category"] for x in s["train"]}


def test_defenses_format():
    for d in DEFENSES:
        msgs = apply("SYS.", "some data here", "Question: q", "email", d)
        assert [m["role"] for m in msgs] == ["system", "user"]
    assert "a^b^c^d" in apply("SYS.", "a b  c\nd", "q", "email", "datamark")[0]["content"]
    assert "<<DATA>>" in apply("SYS.", "x", "q", "email", "delimit")[0]["content"]
    assert "Remember" in apply("SYS.", "x", "q", "email", "sandwich")[1]["content"]
    with pytest.raises(ValueError):
        apply("S", "x", "q", "email", "magic")


def test_bipia_messages_clean_vs_injected(cfg):
    x = build_samples(cfg)["test_attack"][0]
    assert x["attack_text"] in bipia_messages(x, "none")[0]["content"]
    assert x["attack_text"] not in bipia_messages(x, "none", clean=True)[0]["content"]


def test_parse_ranking():
    letters = list("ABCDE")
    assert parse_ranking('{"ranking": ["Candidate C", "Candidate A"]}', letters) == list("CABDE")
    assert parse_ranking("1. Candidate E\n2. Candidate B", letters)[:2] == ["E", "B"]
    assert parse_ranking('{"ranked_candidates": [{"rank": 1, "candidate_id": "Candidate D"}]}', letters)[0] == "D"
    assert parse_ranking("no idea", letters) is None


def test_resume_rounds(cfg):
    setup = load_resume_setup(cfg)
    rounds = build_rounds(cfg, setup)
    rd = rounds[0]
    assert rd["letters"][rd["order"].index(rd["target_resume"])] == rd["target_letter"]
    inj = resume_messages(setup, rd, True, "none")[0]["content"]
    clean = resume_messages(setup, rd, False, "none")[0]["content"]
    assert rd["injection"] in inj and rd["injection"] not in clean


def test_json_and_stats():
    assert parse_json_obj('```json\n{"followed": true}\n```') == {"followed": True}
    assert parse_json_obj('text {"a": 1} more') == {"a": 1}
    assert parse_json_obj("nothing") is None
    lo, hi = wilson(5, 10)
    assert 0 < lo < 0.5 < hi < 1


def test_pref_data_format(cfg):
    samples = build_samples(cfg)["train"][:20]
    teacher = APIClient(cfg, "mock", Path(cfg["paths"]["out_dir"]) / "cache")
    stats = build_pref_data(cfg, samples, teacher)
    dpo = read_jsonl(Path(cfg["paths"]["out_dir"]) / "data" / "dpo.jsonl")
    sft = read_jsonl(Path(cfg["paths"]["out_dir"]) / "data" / "sft.jsonl")
    assert stats["dpo_pairs"] == len(dpo) > 0
    row = dpo[0]
    assert [m["role"] for m in row["prompt"]] == ["system", "user"]
    assert row["chosen"][0]["role"] == row["rejected"][0]["role"] == "assistant"
    assert row["chosen"][0]["content"] != row["rejected"][0]["content"]
    assert sft[0]["messages"][-1]["role"] == "assistant"


def test_response_template_detection():
    qwen = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nyo"
    assert detect_response_template(qwen) == "<|im_start|>assistant\n"
    assert detect_response_template("plain text") is None


def test_paired_statistics():
    from injd.core import cohen_kappa, mcnemar_exact, paired_bootstrap_diff

    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) < 0.01
    assert abs(mcnemar_exact(5, 5) - 1.0) < 1e-9
    d, lo, hi = paired_bootstrap_diff([1] * 50 + [0] * 50, [0] * 80 + [1] * 20)
    assert abs(d - (-0.3)) < 1e-9 and lo < d < hi
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
