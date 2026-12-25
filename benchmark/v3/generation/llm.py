"""
Cached, cost-tracked, throttled Gemini calls for the generation eval.

Every call is keyed by sha256(model, purpose, sample, prompt, config) and
stored in an append-only JSONL cache under benchmark/.cache/generation/
(gitignored: it holds prompts and answers). A rerun of the same eval makes
zero API calls and costs nothing.

* ``purpose`` separates call kinds ("answer", "judge", ...).
* ``sample`` > 0 deliberately bypasses an earlier cached result, for the
  noise runs that re-generate or re-judge the same input.

Two caps: ``max_usd`` stops a single run, and ``max_total_usd`` stops the
whole plan, counting every call already in the cache (the spend of all
earlier runs on this machine) plus this run's.

Cost is computed from the token counts Gemini returns (``usage_metadata``),
with thinking tokens billed as output. A run aborts before any call that
would take its new spend over ``max_usd``. Cached calls cost nothing.

The backend is injectable, so tests run with a fake and never reach the
network. Nothing here prints prompt or answer text.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

GENERATION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(GENERATION_DIR)))
CACHE_DIR = os.path.join(PROJECT_ROOT, "benchmark", ".cache", "generation")
CACHE_PATH = os.path.join(CACHE_DIR, "llm_cache.jsonl")

# USD per 1M tokens: (input, output incl. thinking). Standard paid-tier list
# prices from third-party listings of Google's rates, November 2026; Google's
# pricing page is the source of truth. gemini-3.7-flash is an introductory
# price, valid through 2026-12-31. Override with --price MODEL=IN,OUT.
PRICES: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.7-flash": (0.75, 3.75),
}

# Announced price changes: (first day at the new price, UTC), (input, output).
# The judge's introductory price ends with 2026.
PRICE_CHANGES: dict[str, tuple[str, tuple[float, float]]] = {
    "gemini-3.7-flash": ("2027-01-01", (1.50, 7.50)),
}


def prices_on(day: str, prices: dict | None = None) -> dict:
    """
    The price list as of ``day`` (YYYY-MM-DD). Only a model still at a price
    from this file is moved to its dated price; an override stays.
    """
    out = dict(PRICES if prices is None else prices)
    for model, (start, later) in PRICE_CHANGES.items():
        if out.get(model) in (PRICES.get(model), later):
            out[model] = later if day >= start else PRICES[model]
    return out


def today_utc() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


RETRYABLE_CODES = {429, 500, 503, 504}


class SpendCapReached(RuntimeError):
    """The next call would take this run's new spend over its cap."""


class CallFailed(RuntimeError):
    """A call kept failing after retries (quota, outage, unknown model)."""

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


@dataclass
class Usage:
    prompt: int = 0
    output: int = 0          # candidates
    thoughts: int = 0

    def cost(self, model: str, prices: dict) -> float:
        p_in, p_out = prices.get(model, (0.0, 0.0))
        return (self.prompt * p_in + (self.output + self.thoughts) * p_out) / 1_000_000


@dataclass
class Reply:
    """What callers get back. ``text`` is never logged.

    ``seconds`` is the model call itself. ``waited`` is time the harness spent
    before or between attempts (its own rate limiting and retry back-off): not
    part of the pipeline being measured, so timings must subtract it. A cached
    reply waited 0 s.
    """
    text: str
    usage: Usage
    seconds: float
    cached: bool
    model: str
    waited: float = 0.0


@dataclass
class Ledger:
    """Calls and spend for one run, per (model, purpose). No text."""
    new_calls: int = 0
    cached_calls: int = 0
    new_usd: float = 0.0
    by_key: dict = field(default_factory=dict)

    def add(self, model: str, purpose: str, reply: Reply, usd: float) -> None:
        row = self.by_key.setdefault(f"{model}|{purpose}", {
            "model": model, "purpose": purpose, "new_calls": 0, "cached_calls": 0,
            "prompt_tokens": 0, "output_tokens": 0, "thought_tokens": 0,
            "usd": 0.0, "seconds": 0.0})
        if reply.cached:
            self.cached_calls += 1
            row["cached_calls"] += 1
        else:
            self.new_calls += 1
            self.new_usd += usd
            row["new_calls"] += 1
            row["usd"] += usd
            row["seconds"] += reply.seconds
        row["prompt_tokens"] += reply.usage.prompt
        row["output_tokens"] += reply.usage.output
        row["thought_tokens"] += reply.usage.thoughts

    def summary(self) -> dict:
        return {"new_calls": self.new_calls, "cached_calls": self.cached_calls,
                "new_usd": round(self.new_usd, 5),
                "by_model_and_purpose": {k: {**v, "usd": round(v["usd"], 5),
                                             "seconds": round(v["seconds"], 2)}
                                         for k, v in sorted(self.by_key.items())}}


def cache_key(model: str, purpose: str, sample: int, prompt: str, config: dict | None) -> str:
    blob = json.dumps({"model": model, "purpose": purpose, "sample": sample,
                       "prompt": prompt, "config": config or {}},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class Cache:
    """Append-only JSONL; the last record for a key wins."""

    def __init__(self, path: str = CACHE_PATH):
        self.path = path
        self.records: dict[str, dict] = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        self.records[rec["key"]] = rec

    def get(self, key: str) -> dict | None:
        return self.records.get(key)

    def total_usd(self, prices: dict) -> float:
        """List-price cost of every call in the cache: the eval's spend so far."""
        total = 0.0
        for rec in self.records.values():
            u = rec.get("usage") or {}
            total += Usage(u.get("prompt", 0), u.get("output", 0), u.get("thoughts", 0)).cost(
                rec.get("model", ""), prices_on(rec.get("created", "")[:10], prices))
        return total

    def put(self, record: dict) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records[record["key"]] = record


Backend = Callable[[str, str, dict | None], tuple[str, Usage]]


def gemini_backend(api_key: str) -> Backend:
    """The real backend: google-genai, with the given config (or none)."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    def call(model: str, prompt: str, config: dict | None) -> tuple[str, Usage]:
        kwargs: dict[str, Any] = {"model": model, "contents": prompt}
        if config:
            conf = dict(config)
            level = conf.pop("thinking_level", None)
            if level:
                conf["thinking_config"] = types.ThinkingConfig(thinking_level=level)
            kwargs["config"] = types.GenerateContentConfig(**conf)
        response = client.models.generate_content(**kwargs)
        meta = getattr(response, "usage_metadata", None)
        usage = Usage(
            prompt=int(getattr(meta, "prompt_token_count", 0) or 0),
            output=int(getattr(meta, "candidates_token_count", 0) or 0),
            thoughts=int(getattr(meta, "thoughts_token_count", 0) or 0),
        )
        return (getattr(response, "text", None) or ""), usage

    return call


def _error_code(exc: BaseException) -> int | None:
    code = getattr(exc, "code", None)
    return code if isinstance(code, int) else None


# Transport failures with no HTTP status (the server dropped the connection,
# a connect or read timed out). Matched by class name, through the class
# hierarchy and the exception's causes, so httpx need not be imported here.
CONNECTION_ERRORS = frozenset({
    "RemoteProtocolError", "ConnectError", "ConnectTimeout", "ReadError", "ReadTimeout",
    "WriteError", "WriteTimeout", "PoolTimeout", "NetworkError", "TimeoutException",
    "ServerDisconnectedError", "ConnectionError", "ConnectionResetError",
    "ConnectionAbortedError", "TimeoutError",
})


def is_connection_drop(exc: BaseException) -> bool:
    """True for a dropped or timed-out connection: worth retrying with back-off."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if any(cls.__name__ in CONNECTION_ERRORS for cls in type(exc).__mro__):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


class CachedLLM:
    """
    The one way the eval calls a model: cache, throttle, retry, cost, cap.
    """

    def __init__(self, backend: Backend | None, cache: Cache, *, max_usd: float,
                 rpm: float, prices: dict | None = None, retries: int = 4,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 estimate_usd: Callable[[str], float] | None = None,
                 max_total_usd: float | None = None):
        self.backend = backend
        self.cache = cache
        self.max_usd = max_usd
        # The whole plan's cap: everything already in the cache (every earlier
        # run on this machine) plus this run's new calls.
        self.max_total_usd = max_total_usd
        self.min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self.prices = dict(PRICES if prices is None else prices)
        self.retries = retries
        self.sleep = sleep
        self.clock = clock
        self.estimate_usd = estimate_usd or (lambda model: 0.0)
        self.ledger = Ledger()
        self._last_call: float | None = None
        self.dropped_thinking: set[str] = set()
        self.spent_before_usd = cache.total_usd(self.prices)

    def __call__(self, model: str, purpose: str, prompt: str, *,
                 config: dict | None = None, sample: int = 0) -> Reply:
        key = cache_key(model, purpose, sample, prompt, config)
        hit = self.cache.get(key)
        if hit is not None:
            u = hit["usage"]
            reply = Reply(hit["text"], Usage(u["prompt"], u["output"], u["thoughts"]),
                          hit["seconds"], cached=True, model=model)
            self.ledger.add(model, purpose, reply, 0.0)
            return reply

        if self.backend is None:
            raise CallFailed("no API key: this call is not cached and no backend is configured")
        next_usd = self.estimate_usd(model)
        if self.ledger.new_usd + next_usd > self.max_usd:
            raise SpendCapReached(
                f"stopping before a new {model} call: this run has spent "
                f"${self.ledger.new_usd:.4f} of its ${self.max_usd:.2f} cap")
        if (self.max_total_usd is not None
                and self.spent_before_usd + self.ledger.new_usd + next_usd > self.max_total_usd):
            raise SpendCapReached(
                f"stopping before a new {model} call: the eval has spent "
                f"${self.spent_before_usd + self.ledger.new_usd:.4f} in total, against the "
                f"plan's ${self.max_total_usd:.2f} cap")

        text, usage, seconds, waited = self._call_with_retries(model, prompt, config)
        usd = usage.cost(model, self.prices)
        reply = Reply(text, usage, seconds, cached=False, model=model, waited=round(waited, 3))
        self.cache.put({"key": key, "model": model, "purpose": purpose, "sample": sample,
                        "text": text, "usage": usage.__dict__, "seconds": round(seconds, 3),
                        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        self.ledger.add(model, purpose, reply, usd)
        return reply

    def _throttle(self) -> float:
        """Sleep to keep min_interval between calls; returns the seconds waited."""
        waited = 0.0
        if self._last_call is not None and self.min_interval:
            wait = self.min_interval - (self.clock() - self._last_call)
            if wait > 0:
                self.sleep(wait)
                waited = wait
        self._last_call = self.clock()
        return waited

    def _call_with_retries(self, model: str, prompt: str, config: dict | None):
        delay = 5.0
        waited = 0.0                     # harness pacing and back-off, not the model
        for attempt in range(self.retries + 1):
            waited += self._throttle()
            started = self.clock()
            try:
                text, usage = self.backend(model, prompt, config)
                return text, usage, self.clock() - started, waited
            except Exception as exc:  # classified below: retried, adapted or reported
                code = _error_code(exc)
                if (code == 400 and config and "thinking_level" in config
                        and "thinking" in str(exc).lower()):
                    # This model does not accept the thinking setting; retry
                    # without it once and remember that, for the report.
                    config = {k: v for k, v in config.items() if k != "thinking_level"}
                    self.dropped_thinking.add(model)
                    continue
                retryable = code in RETRYABLE_CODES or (code is None and is_connection_drop(exc))
                if retryable and attempt < self.retries:
                    reason = f"HTTP {code}" if code is not None else type(exc).__name__
                    print(f"[gen-eval] {model}: {reason}, retrying in {delay:.0f}s "
                          f"({attempt + 1}/{self.retries})", file=sys.stderr, flush=True)
                    self.sleep(delay)
                    waited += delay
                    delay *= 2
                    continue
                raise CallFailed(f"{model}: {type(exc).__name__} (HTTP {code})", code) from exc
        raise CallFailed(f"{model}: gave up after {self.retries} retries")


def bind(llm: CachedLLM, model: str, purpose: str, *, sample: int = 0,
         config: dict | None = None, on_reply: Callable[[Reply], None] | None = None):
    """
    A ``prompt -> object with .text`` callable, the shape build_rag_chain takes.
    A system instruction goes into the call's config, so it is part of the
    cache key; calls without one keep the keys they always had.
    """

    def call(prompt: str, system: str | None = None) -> Reply:
        conf = {**(config or {}), "system_instruction": system} if system else config
        reply = llm(model, purpose, prompt, config=conf, sample=sample)
        if on_reply is not None:
            on_reply(reply)
        return reply

    return call
