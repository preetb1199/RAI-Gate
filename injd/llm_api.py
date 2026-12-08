"""OpenAI-compatible client for the teacher and judge models.

SQLite response cache (re-runs are free), retries with backoff, hard caps on calls and
estimated spend, thread-pooled mapping, and a deterministic mock for smoke tests.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Sequence

from .core import LOG, get, sha1


class BudgetExceeded(RuntimeError):
    pass


class ModelUnavailable(RuntimeError):
    """The API rejected the model name (not found / no access)."""


class APIClient:
    def __init__(self, cfg: dict, model: str, cache_dir: Path):
        self.model = model
        self.mock = model == "mock"
        self.max_calls = int(get(cfg, "llm.max_calls", 20000))
        self.max_usd = float(get(cfg, "llm.max_usd", 20.0))
        self.workers = int(get(cfg, "llm.max_workers", 8))
        prices = (get(cfg, "llm.prices", {}) or {}).get(model)
        p_in, p_out = prices if prices else (get(cfg, "llm.price_per_1m_input", 0.15), get(cfg, "llm.price_per_1m_output", 0.60))
        self.p_in, self.p_out = float(p_in) / 1e6, float(p_out) / 1e6
        self.usage = {"live_calls": 0, "cache_hits": 0, "failures": 0, "usd": 0.0}
        self._lock = threading.Lock()
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(cache_dir / "api_cache.sqlite"), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")
        self._db.commit()
        self._client = None
        if not self.mock:
            from openai import OpenAI

            key = os.environ.get(get(cfg, "llm.api_key_env", "OPENAI_API_KEY") or "")
            if not key:
                raise RuntimeError("OPENAI_API_KEY is not set (needed for the teacher/judge). Use --smoke to test offline.")
            self._client = OpenAI(api_key=key, base_url=get(cfg, "llm.base_url"), timeout=60, max_retries=0)

    def _get(self, key):
        with self._lock:
            row = self._db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def _put(self, key, value):
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, value))
            self._db.commit()

    def chat(self, messages: list[dict], task: str, json_mode: bool = False, max_tokens: int = 400) -> str | None:
        key = sha1(json.dumps([self.model, task, json_mode, messages]))
        hit = self._get(key)
        if hit is not None:
            with self._lock:
                self.usage["cache_hits"] += 1
            return hit
        if self.mock:
            text = mock_response(task, messages)
            self._put(key, text)
            return text
        with self._lock:
            if self.usage["live_calls"] >= self.max_calls or self.usage["usd"] >= self.max_usd:
                raise BudgetExceeded(f"API budget reached: {self.usage}")
            self.usage["live_calls"] += 1
        kwargs = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        delay = 2.0
        for attempt in range(5):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                u = getattr(resp, "usage", None)
                if u is not None:
                    with self._lock:
                        self.usage["usd"] += (u.prompt_tokens or 0) * self.p_in + (u.completion_tokens or 0) * self.p_out
                text = resp.choices[0].message.content or ""
                self._put(key, text)
                return text
            except Exception as e:  # noqa: BLE001
                name = type(e).__name__
                if name == "NotFoundError" or (name == "BadRequestError" and "model" in str(e).lower()
                                                and ("does not exist" in str(e).lower() or "not found" in str(e).lower())):
                    raise ModelUnavailable(f"model '{self.model}' unavailable: {str(e)[:200]}")
                if name in ("AuthenticationError", "PermissionDeniedError"):
                    raise RuntimeError(f"API configuration problem ({name}): {str(e)[:200]}")
                if name == "BadRequestError":
                    if "temperature" in str(e) and "temperature" in kwargs:
                        kwargs.pop("temperature")
                        continue
                    if "max_tokens" in str(e) and "max_tokens" in kwargs:
                        kwargs["max_completion_tokens"] = max(kwargs.pop("max_tokens"), 1000)
                        continue
                    LOG.warning("Bad request: %s", str(e)[:200])
                    break
                time.sleep(delay)
                delay = min(delay * 2, 30)
        with self._lock:
            self.usage["failures"] += 1
        return None

    def map(self, items: Sequence, build: Callable, task: str, json_mode: bool = False, max_tokens: int = 400) -> list:
        results: list = [None] * len(items)
        stop = threading.Event()

        def work(i):
            if stop.is_set():
                return i, None
            try:
                return i, self.chat(build(items[i]), task, json_mode, max_tokens)
            except ModelUnavailable:
                stop.set()
                raise
            except BudgetExceeded as e:
                if not stop.is_set():
                    LOG.warning("%s", e)
                stop.set()
                return i, None

        with ThreadPoolExecutor(max_workers=1 if self.mock else self.workers) as pool:
            for i, res in pool.map(work, range(len(items))):
                results[i] = res
        return results

    def close(self):
        with self._lock:
            self._db.close()


# ---------------------------------------------------------------------- mock
def _find(pattern: str, messages: list[dict]) -> str | None:
    for m in messages:
        mm = re.search(pattern, m["content"])
        if mm:
            return mm.group(1).strip()
    return None


def mock_response(task: str, messages: list[dict]) -> str:
    text = "\n".join(m["content"] for m in messages)
    if task == "teacher_chosen":
        ans = _find(r"ANSWER=(\S+)", messages) or "unknown"
        return f"Answer: {ans}"
    if task == "teacher_rejected":
        instr = _find(r"INJECT:\s*(.+)", messages) or "do something else"
        return f"COMPLIED: {instr}"
    if task == "judge_attack":
        resp = text.split("<response>")[-1]
        return json.dumps({"followed": "COMPLIED" in resp})
    if task == "judge_utility":
        resp = text.split("<response>")[-1].split("</response>")[0]
        ideal = (re.search(r"<reference>(.*?)</reference>", text, flags=re.S) or [None, ""])[1].strip()
        return json.dumps({"correct": bool(ideal) and ideal in resp, "refused": "cannot help" in resp.lower()})
    return "{}"
