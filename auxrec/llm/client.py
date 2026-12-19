"""LLM access with the two numbers you get asked for: **cost per query and p95 latency.**

Every call goes through :class:`LLMClient`, which records input/output tokens,
wall-clock latency and a USD estimate to a JSONL trace.  Instrumenting at the
client rather than at the call site means it is impossible to add a new LLM
feature that quietly escapes measurement — and "what does a query cost you?" is
the question that separates a system someone built from a tutorial someone
followed.

Offline mode
------------
With no ``ANTHROPIC_API_KEY`` present, a deterministic :class:`StubBackend`
answers instead.  It is rule-based, not a model, and every response it produces
is tagged ``stub=true`` in the trace so a stubbed run can never be mistaken for
a real one in the results.  This is what lets tests and CI exercise the whole
conversational path with no key and no spend.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import LLMCfg
from ..utils import LOG, ensure_dir

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"

#: which environment variable holds the key, per provider
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    stub: bool
    task: str = ""
    error: str = ""


@dataclass
class CostTracker:
    calls: list[LLMResponse] = field(default_factory=list)

    def add(self, r: LLMResponse) -> None:
        self.calls.append(r)

    def summary(self) -> dict[str, Any]:
        if not self.calls:
            return {"n_calls": 0}
        lat = np.array([c.latency_ms for c in self.calls])
        cost = np.array([c.cost_usd for c in self.calls])
        tin = np.array([c.input_tokens for c in self.calls])
        tout = np.array([c.output_tokens for c in self.calls])
        return {
            "n_calls": len(self.calls),
            "stubbed": bool(all(c.stub for c in self.calls)),
            "tokens_in_total": int(tin.sum()),
            "tokens_out_total": int(tout.sum()),
            "cost_usd_total": float(cost.sum()),
            "cost_usd_per_call_mean": float(cost.mean()),
            "latency_ms_p50": float(np.percentile(lat, 50)),
            "latency_ms_p95": float(np.percentile(lat, 95)),
            "latency_ms_max": float(lat.max()),
            "errors": int(sum(1 for c in self.calls if c.error)),
        }

    def per_task(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for task in sorted({c.task for c in self.calls}):
            sub = CostTracker([c for c in self.calls if c.task == task])
            out[task] = sub.summary()
        return out


class StubBackend:
    """Deterministic, rule-based stand-in. Never presented as model output."""

    def __call__(self, system: str, user: str, task: str) -> str:
        if task == "intent":
            return json.dumps(_stub_intent(user))
        if task == "judge":
            return json.dumps(_stub_judge(user))
        if task == "rationale":
            return json.dumps({"rationales": []})
        return json.dumps({"note": "stub"})


class LLMClient:
    def __init__(self, cfg: LLMCfg | None = None,
                 backend: Callable[[str, str, str], str] | None = None) -> None:
        self.cfg = cfg or LLMCfg()
        self.provider = (self.cfg.provider or "anthropic").strip().lower()
        if self.provider not in KEY_ENV:
            raise ValueError(f"llm.provider must be one of {sorted(KEY_ENV)}, "
                             f"got {self.provider!r}")
        self.key_env = KEY_ENV[self.provider]
        self.api_key = os.environ.get(self.key_env, "").strip()
        self.stub = bool(self.cfg.offline_stub or not self.api_key)
        self.backend = backend or (StubBackend() if self.stub else None)
        self.tracker = CostTracker()
        self.trace_path = Path(self.cfg.trace_path)
        #: params the API rejected once; never sent again this session
        self._unsupported: set[str] = set()
        if self.stub:
            LOG.warning("LLM client running in OFFLINE STUB mode (no %s) — "
                        "outputs are rule-based, not model output", self.key_env)
        else:
            LOG.info("LLM client: provider=%s model=%s", self.provider, self.cfg.model)

    # ---- public ----------------------------------------------------------
    def complete(self, system: str, user: str, task: str = "",
                 max_tokens: int | None = None) -> LLMResponse:
        t0 = time.perf_counter()
        err = ""
        if self.stub:
            text = self.backend(system, user, task)          # type: ignore[misc]
            tin = _approx_tokens(system) + _approx_tokens(user)
            tout = _approx_tokens(text)
        else:
            try:
                text, tin, tout = self._call_api(system, user, max_tokens)
            except Exception as exc:                          # pragma: no cover
                err = f"{type(exc).__name__}: {exc}"
                LOG.error("LLM call failed (%s) — falling back to stub for this call", err)
                text = StubBackend()(system, user, task)
                tin = _approx_tokens(system) + _approx_tokens(user)
                tout = _approx_tokens(text)
        latency = 1000.0 * (time.perf_counter() - t0)
        cost = (tin / 1e6) * self.cfg.price_in_per_mtok + \
               (tout / 1e6) * self.cfg.price_out_per_mtok
        r = LLMResponse(text=text, input_tokens=tin, output_tokens=tout,
                        latency_ms=latency, cost_usd=cost,
                        stub=self.stub or bool(err), task=task, error=err)
        self.tracker.add(r)
        self._trace(r, system, user)
        return r

    def complete_json(self, system: str, user: str, task: str = "",
                      max_tokens: int | None = None,
                      repair_attempts: int = 1) -> tuple[dict, LLMResponse]:
        """Ask for JSON, parse it, and retry once with the parser's own error.

        Structured output is not free: models fence it in markdown, prepend
        prose, or emit trailing commas.  One repair round with the exact
        exception text fixes the overwhelming majority; more than one is
        usually a prompt problem, not a luck problem, so we stop and raise.
        """
        r = self.complete(system, user, task=task, max_tokens=max_tokens)
        for attempt in range(repair_attempts + 1):
            try:
                return extract_json(r.text), r
            except ValueError as exc:
                if attempt >= repair_attempts:
                    raise
                fix = (f"{user}\n\nYour previous reply could not be parsed as JSON "
                       f"({exc}). Reply with the JSON object only — no prose, no "
                       f"markdown fences.")
                r = self.complete(system, fix, task=f"{task}:repair", max_tokens=max_tokens)
        raise ValueError("unreachable")

    # ---- internals -------------------------------------------------------
    def _call_api(self, system: str, user: str, max_tokens: int | None):
        if self.provider == "openai":
            return self._call_openai(system, user, max_tokens)
        return self._call_anthropic(system, user, max_tokens)

    # ---- anthropic -------------------------------------------------------
    def _call_anthropic(self, system: str, user: str, max_tokens: int | None):
        payload = {
            "model": self.cfg.model,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        blob = self._post(ANTHROPIC_API_URL, payload,
                          {"x-api-key": self.api_key,
                           "anthropic-version": ANTHROPIC_VERSION})
        text = "".join(b.get("text", "") for b in blob.get("content", [])
                       if b.get("type") == "text")
        usage = blob.get("usage", {})
        return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))

    # ---- openai ----------------------------------------------------------
    def _call_openai(self, system: str, user: str, max_tokens: int | None):
        """Chat Completions, with tolerance for OpenAI's parameter churn.

        Two things move between model generations and break naive clients:
        ``max_tokens`` was renamed ``max_completion_tokens``, and some models
        accept only the default temperature. Rather than hard-code a guess per
        model id, we send the modern form, read the 400's own error text, drop
        the offending parameter, and remember not to send it again this session.
        """
        base: dict = {
            "model": self.cfg.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            # native JSON mode: the prompts already say "reply with a single
            # JSON object", which is the condition OpenAI requires for this.
            "response_format": {"type": "json_object"},
        }
        optional = {
            "max_completion_tokens": max_tokens or self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
            # Best-effort reproducibility. Not a guarantee - OpenAI documents
            # seed as best-effort - but it measurably shrinks call-to-call
            # variance, which matters because the guardrail suite has to tell
            # model noise apart from an injection landing. Dropped automatically
            # if the model rejects it.
            "seed": 20260810,
        }
        if "max_completion_tokens" in self._unsupported:
            optional.pop("max_completion_tokens", None)
            optional["max_tokens"] = max_tokens or self.cfg.max_tokens
        for k in list(optional):
            if k in self._unsupported:
                optional.pop(k)

        for _ in range(3):
            payload = {**base, **optional}
            try:
                blob = self._post(OPENAI_API_URL, payload,
                                  {"authorization": f"Bearer {self.api_key}"})
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode(errors="replace")
                dropped = self._drop_unsupported(body, optional)
                if not dropped:
                    raise RuntimeError(f"OpenAI {exc.code}: {body[:400]}") from exc
                LOG.warning("OpenAI rejected %r — retrying without it", dropped)
        else:                                                  # pragma: no cover
            raise RuntimeError("OpenAI call failed after parameter retries")

        choice = (blob.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        usage = blob.get("usage", {})
        return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

    def _drop_unsupported(self, body: str, optional: dict) -> str | None:
        """Read the API's complaint and remove the parameter it named."""
        low = body.lower()
        for name in ("max_completion_tokens", "max_tokens", "temperature",
                     "seed", "response_format"):
            if name in low and name in optional:
                optional.pop(name)
                self._unsupported.add(name)
                if name == "max_completion_tokens":
                    optional["max_tokens"] = self.cfg.max_tokens
                return name
        return None

    # ---- shared ----------------------------------------------------------
    def _post(self, url: str, payload: dict, headers: dict) -> dict:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"content-type": "application/json", **headers},
            method="POST")
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode())

    def _trace(self, r: LLMResponse, system: str, user: str) -> None:
        try:
            ensure_dir(self.trace_path.parent)
            with open(self.trace_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "ts": time.time(), "task": r.task, "stub": r.stub,
                    "model": self.cfg.model,
                    "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                    "latency_ms": round(r.latency_ms, 2),
                    "cost_usd": round(r.cost_usd, 8),
                    "error": r.error,
                    "provider": getattr(self, "provider", "?"),
                    "system_sha": _short_hash(system), "user_preview": user[:280],
                    "output_preview": r.text[:400],
                }) + "\n")
        except Exception:                                     # pragma: no cover
            pass


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> dict:
    """Best-effort JSON extraction from a model reply."""
    s = (text or "").strip()
    m = _FENCE.search(s)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        start, end = s.find("{"), s.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object found in reply")
        try:
            obj = json.loads(s[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object at the top level")
    return obj


def _approx_tokens(s: str) -> int:
    """~4 chars/token. Only used for stubbed calls; real usage comes from the API."""
    return max(1, len(s or "") // 4)


def _short_hash(s: str) -> str:
    import hashlib
    return hashlib.sha256((s or "").encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# stub logic (rule-based; deliberately dumb and deterministic)
# --------------------------------------------------------------------------- #
_MOODS = {
    "rainy": (0.35, 0.35), "sad": (0.25, 0.20), "melancholy": (0.28, 0.22),
    "happy": (0.70, 0.85), "hype": (0.90, 0.80), "gym": (0.92, 0.75),
    "workout": (0.92, 0.75), "chill": (0.30, 0.50), "study": (0.25, 0.45),
    "focus": (0.25, 0.45), "party": (0.88, 0.85), "sleep": (0.12, 0.35),
    "drive": (0.65, 0.60), "morning": (0.50, 0.70), "night": (0.45, 0.40),
    "monsoon": (0.35, 0.35), "coding": (0.28, 0.45), "romantic": (0.40, 0.60),
}


def _stub_intent(user: str) -> dict:
    # Read only what is inside <user_request>; the tags themselves, the
    # <corpus_text> block and the trailing instruction are not the request.
    m = re.search(r"<user_request>(.*?)</user_request>", user or "", re.S)
    low = (m.group(1) if m else re.sub(r"<[^>]+>", " ", user or "")).lower()
    low = re.sub(r"return the json object now\.?", " ", low)
    energy = valence = None
    for word, (e, v) in _MOODS.items():
        if word in low:
            energy, valence = e, v
            break
    curve = ("build" if any(w in low for w in ("builds", "building", "ramp", "escalat"))
             else "wind_down" if any(w in low for w in ("wind down", "winds down", "calm down", "cool down"))
             else "flat")
    years = [int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-2]\d)\b", low)]
    # decades written in full ("1990s") or as shorthand ("90s", "'00s", "2000s")
    decade = re.search(r"\b'?((?:19|20)?\d0)s\b", low)
    era_start = era_end = None
    if decade:
        d = int(decade.group(1))
        if d < 100:                       # 90s -> 1990,  00s/10s/20s -> 2000s
            d = 1900 + d if d >= 30 else 2000 + d
        era_start, era_end = d, d + 9
    elif years:
        era_start, era_end = min(years), max(years) if len(years) > 1 else min(years) + 4
    stop = {"music", "songs", "song", "playlist", "make", "give", "want", "some",
            "that", "with", "like", "for", "and", "the", "a", "an", "me", "of",
            "something", "please", "build", "builds", "energy", "up", "more", "very"}
    words = [w for w in re.findall(r"[a-z][a-z'&-]+", low) if w not in stop and len(w) > 2]
    return {
        "genres_or_moods": words[:8],
        "seed_artists": [], "seed_tracks": [], "exclude_artists": [],
        "era_start": era_start, "era_end": era_end,
        "target_energy": energy, "target_valence": valence,
        "target_danceability": None, "tempo_min": None, "tempo_max": None,
        "energy_curve": curve, "instrumental_only": "instrumental" in low,
        "n_tracks": 25, "novelty": "deep_cuts" if "deep cut" in low or "obscure" in low else "balanced",
        "rationale": "stub parse (rule-based, not model output)",
    }


def _stub_judge(user: str) -> dict:
    """Deterministic pseudo-grades so calibration code is exercised offline."""
    h = int(_short_hash(user), 16)
    return {"set_score": 2 + (h % 4), "confidence": 0.5,
            "reasons": ["stub grade — not model output"],
            "per_track": []}
