"""Process-local Groq budgets and question-scoped usage without prompt logging."""

import os
import re
from collections import defaultdict, deque
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from threading import Lock
from time import monotonic, perf_counter

from dotenv import dotenv_values

from app.config import ANSWER_MODELS, ROOT

TEXT_MODELS = {ANSWER_MODELS["groq"], "openai/gpt-oss-20b", "openai/gpt-oss-120b"}
RATE_HEADERS = ("retry-after", "x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens",
                "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens")
_trace = ContextVar("groq_trace", default=None)
_attempts = defaultdict(deque)
_cooldown = {}
_lock = Lock()


@lru_cache(maxsize=1)
def file_settings():
    return dotenv_values(ROOT / ".env", encoding="utf-8-sig", interpolate=False)


def setting(name, default):
    return os.environ.get(name) or file_settings().get(name) or default


def limit(name, default, maximum):
    return max(1, min(int(setting(name, default)), maximum))


def selected_model(vision=False):
    model = ANSWER_MODELS["groq"] if vision else setting("MAINTIDOC_GROQ_TEXT_MODEL", ANSWER_MODELS["groq"])
    if model not in TEXT_MODELS:
        raise ValueError("Modèle texte Groq inconnu. Vérifiez MAINTIDOC_GROQ_TEXT_MODEL.")
    return model


def input_limit():
    return limit("MAINTIDOC_GROQ_INPUT_TOKENS", 2800, 6500)


def estimate(messages):
    """Conservative planning heuristic for text. Provider usage is recorded separately."""
    data = [part["text"] for message in messages for part in (
        [{"text": message["content"]}] if isinstance(message["content"], str)
        else [part for part in message["content"] if part["type"] == "text"]
    )]
    return 32 + sum((len(text.encode("utf-8")) + 2) // 3 for text in data)


@contextmanager
def trace_question():
    calls = []
    token = _trace.set(calls)
    try:
        yield calls
    finally:
        _trace.reset(token)


def metrics(calls):
    fields = ("input_tokens", "output_tokens", "total_tokens")
    return {**{key: sum(call[key] or 0 for call in calls) if not calls or any(call[key] is not None for call in calls) else None
               for key in fields},
            "api_calls": len(calls), "retries": sum(call["retry"] for call in calls),
            "unmeasured_calls": sum(call["total_tokens"] is None for call in calls),
            "provider_ms": sum(call["ms"] for call in calls), "calls": calls}


def generation_calls():
    calls = _trace.get() or []
    return sum(call["purpose"] in {"generation", "citation_correction"} for call in calls)


def record(model, purpose, started, retry, status, usage=None, headers=None):
    calls = _trace.get()
    if calls is not None:
        calls.append(dict(model=model, purpose=purpose, status=status, retry=retry,
                          ms=round((perf_counter() - started) * 1000),
                          input_tokens=getattr(usage, "prompt_tokens", None),
                          output_tokens=getattr(usage, "completion_tokens", None),
                          total_tokens=getattr(usage, "total_tokens", None),
                          limits={key: headers[key] for key in RATE_HEADERS if headers and key in headers}))


def record_local(model, purpose, started, retry, response=None, status=None):
    calls = _trace.get()
    if calls is not None:
        prompt = getattr(response, "prompt_eval_count", None)
        output = getattr(response, "eval_count", None)
        calls.append(dict(model=model, purpose=purpose, status=status, retry=retry,
                          ms=round((perf_counter() - started) * 1000),
                          input_tokens=prompt, output_tokens=output,
                          total_tokens=prompt + output if prompt is not None and output is not None else None))


def seconds(value):
    if not value:
        return 0.
    try:
        return max(0., float(value))
    except ValueError:
        units = {"h": 3600, "m": 60, "s": 1, "ms": .001}
        return sum(float(n) * units[unit] for n, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", value))


def retry_delay(headers):
    delays = [seconds(headers.get("retry-after"))]
    for resource in ("tokens", "requests"):
        if headers.get(f"x-ratelimit-remaining-{resource}") == "0":
            delays.append(seconds(headers.get(f"x-ratelimit-reset-{resource}")))
    return max(delays)


def block(model, delay):
    with _lock:
        _cooldown[model] = max(_cooldown.get(model, 0), monotonic() + delay)


def remaining_wait(model):
    with _lock:
        return max(0, _cooldown.get(model, 0) - monotonic())


def reserve(model, tokens):
    """Reserve one call against this process's four configured rolling limits."""
    bounds = tuple(limit("MAINTIDOC_GROQ_" + label, default, default) for label, default in (
        ("RPM", 30), ("RPD", 1000), ("TPM", 8000), ("TPD", 200000),
    ))
    now = monotonic()
    with _lock:
        if _cooldown.get(model, 0) > now:
            return None
        entries = _attempts[model]
        while entries and entries[0][0] <= now - 86400:
            entries.popleft()
        minute = [item for item in entries if item[0] > now - 60]
        rpm, rpd, tpm, tpd = bounds
        if (len(minute) >= rpm or len(entries) >= rpd or sum(item[1] for item in minute) + tokens > tpm
                or sum(item[1] for item in entries) + tokens > tpd):
            return None
        reservation = [now, tokens]
        entries.append(reservation)
        return reservation


def settle(reservation, usage=None, *, rejected=False):
    with _lock:
        if rejected:
            reservation[1] = 0
        elif usage and usage.total_tokens is not None:
            reservation[1] = max(0, int(usage.total_tokens))
