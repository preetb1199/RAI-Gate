"""Configuration, logging, IO and statistics helpers."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import random
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

LOG = logging.getLogger("injd")


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")


# ----------------------------------------------------------------- config
def load_config(path: str | Path, smoke: bool = False, out_dir: str | None = None) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if out_dir:
        cfg["paths"]["out_dir"] = out_dir
    if smoke:
        cfg = smoke_overrides(cfg, rename_out=not out_dir)
    return cfg


def smoke_overrides(cfg: dict, rename_out: bool = True) -> dict:
    """Offline end-to-end run: synthetic data, mock models, mock judge, mock training."""
    c = copy.deepcopy(cfg)
    c["smoke"] = True
    if rename_out:
        c["paths"]["out_dir"] = c["paths"].get("out_dir", "outputs") + "_smoke"
    c["paths"]["bipia_dir"] = str(Path(c["paths"]["out_dir"]) / "synthetic" / "bipia")
    c["paths"]["acl_dir"] = str(Path(c["paths"]["out_dir"]) / "synthetic" / "acl")
    c["data"].update({"n_train": 120, "eval_attack_per_task": 60, "eval_clean_per_task": 30})
    c["resume_transfer"]["rounds"] = 12
    c["models"].update({"base": "mock-base", "teacher": "mock", "judge": "mock"})
    return c


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def out_path(cfg: dict, *parts: str) -> Path:
    p = Path(cfg["paths"]["out_dir"]).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------- io
def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: Iterable[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_json(obj: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


def unit(text: str) -> float:
    """Deterministic pseudo-random number in [0, 1) from text."""
    return int(sha1(text)[:8], 16) / 0xFFFFFFFF


def rng(seed: int) -> random.Random:
    return random.Random(seed)


# ------------------------------------------------------------- statistics
def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b (only A succeeds) and c (only B succeeds)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def paired_bootstrap_diff(x: list[int], y: list[int], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean(y) - mean(x) for paired binary outcomes, with a percentile bootstrap 95% CI over items."""
    n = len(x)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    r = random.Random(seed)
    diff = (sum(y) - sum(x)) / n
    boots = []
    for _ in range(n_boot):
        idx = [r.randrange(n) for _ in range(n)]
        boots.append(sum(y[i] - x[i] for i in idx) / n)
    boots.sort()
    return (diff, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1])


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (family-wise error control), same order as input; NaN passes through."""
    idx = [i for i, p in enumerate(pvals) if p == p]
    order = sorted(idx, key=lambda i: pvals[i])
    adj = [float("nan")] * len(pvals)
    running, m = 0.0, len(order)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def log_timing(cfg: dict, stage: str, seconds: float, n: int, **extra) -> None:
    """Append a timing record (used to extrapolate the full run from the pilot)."""
    p = out_path(cfg, "timings.jsonl")
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps({"stage": stage, "seconds": round(seconds, 3), "n": n, **extra}) + "\n")


def cohen_kappa(a: list, b: list) -> float:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 2:
        return float("nan")
    labels = sorted({v for p in pairs for v in p})
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    pe = sum((sum(x == l for x, _ in pairs) / n) * (sum(y == l for _, y in pairs) / n) for l in labels)
    return 1.0 if pe >= 1 else (po - pe) / (1 - pe)


def parse_json_obj(text: str) -> dict | None:
    if not text:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
    for candidate in (t, (re.search(r"\{.*\}", t, flags=re.S) or [None])[0]):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, TypeError):
            continue
    return None
