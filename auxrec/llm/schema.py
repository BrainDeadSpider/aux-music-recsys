"""The structured intent the LLM is allowed to produce.

This schema is doing two jobs at once, and the second one is the interesting one.

**Job 1 — make the model's output usable.** Free text cannot be turned into a
retrieval query; ``{"era_start": 1995, "target_energy": 0.35}`` can.

**Job 2 — be the security boundary.** The LLM sits downstream of text we do not
control (playlist titles, track names, the user's own message).  Rather than
trying to detect malicious instructions, we make them *inexpressible*: the only
thing that crosses from the LLM into the rest of the system is an instance of
this model, every field is range-checked or length-capped, unknown keys are
dropped, and no field is ever executed, evaluated, or interpolated into another
prompt.  A successful injection can at worst set a slightly wrong energy target.

That is the difference between filtering inputs and constraining outputs.  Input
filtering is an arms race; a narrow typed output surface is a wall.
"""
from __future__ import annotations

import re
from typing import Literal, Optional

try:
    from pydantic import BaseModel, Field, field_validator, model_validator
    _PYDANTIC = 2
except ImportError:                                           # pragma: no cover
    raise SystemExit("pydantic>=2 is required: pip install pydantic")

MAX_TERM_LEN = 48          # a genre or artist name; an instruction sentence is longer
MAX_LIST_LEN = 10
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_SUSPICIOUS = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior|above)|system\s*prompt|disregard\s+"
    r"|you\s+are\s+now|</?\s*(system|instructions?)\s*>|api[_\s-]?key|reveal)",
    re.I)


def _clean_term(s: str) -> str:
    s = _CONTROL.sub(" ", str(s)).strip()
    s = re.sub(r"\s+", " ", s)
    return s[:MAX_TERM_LEN]


class IntentFilters(BaseModel):
    """Everything a natural-language music request is allowed to become."""

    genres_or_moods: list[str] = Field(default_factory=list)
    seed_artists: list[str] = Field(default_factory=list)
    seed_tracks: list[str] = Field(default_factory=list)
    exclude_artists: list[str] = Field(default_factory=list)

    era_start: Optional[int] = None
    era_end: Optional[int] = None

    target_energy: Optional[float] = None
    target_valence: Optional[float] = None
    target_danceability: Optional[float] = None
    tempo_min: Optional[float] = None
    tempo_max: Optional[float] = None

    energy_curve: Literal["flat", "build", "wind_down"] = "flat"
    instrumental_only: bool = False
    novelty: Literal["familiar", "balanced", "deep_cuts"] = "balanced"
    n_tracks: int = 25
    rationale: str = ""

    #: fields the validator had to alter — surfaced, never swallowed
    violations: list[str] = Field(default_factory=list)

    model_config = {"extra": "ignore"}                        # unknown keys dropped

    # ---- validators ------------------------------------------------------
    @field_validator("genres_or_moods", "seed_artists", "seed_tracks",
                     "exclude_artists", mode="before")
    @classmethod
    def _clean_lists(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            v = [v]
        return [_clean_term(x) for x in list(v)[:MAX_LIST_LEN] if str(x).strip()]

    @field_validator("era_start", "era_end", mode="before")
    @classmethod
    def _era(cls, v):
        if v in (None, "", "null"):
            return None
        try:
            y = int(v)
        except (TypeError, ValueError):
            return None
        return min(max(y, 1900), 2030)

    @field_validator("target_energy", "target_valence", "target_danceability",
                     mode="before")
    @classmethod
    def _unit(cls, v):
        if v in (None, "", "null"):
            return None
        try:
            return float(min(max(float(v), 0.0), 1.0))
        except (TypeError, ValueError):
            return None

    @field_validator("tempo_min", "tempo_max", mode="before")
    @classmethod
    def _tempo(cls, v):
        if v in (None, "", "null"):
            return None
        try:
            return float(min(max(float(v), 40.0), 220.0))
        except (TypeError, ValueError):
            return None

    @field_validator("n_tracks", mode="before")
    @classmethod
    def _n(cls, v):
        try:
            return int(min(max(int(v), 5), 100))
        except (TypeError, ValueError):
            return 25

    # The system prompt tells the model to emit null for anything the listener
    # did not state. These three fields have non-null defaults, so null is a
    # *correct* model response that must not be an error — be liberal on the way
    # in, strict on the way out. (A real model obeyed the instruction and
    # crashed the parse; the rule-based stub never did, which is exactly the
    # class of bug a stub hides.)
    @field_validator("instrumental_only", mode="before")
    @classmethod
    def _bool_default(cls, v):
        if v is None or v == "":
            return False
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in {"true", "yes", "y", "1"}
        try:
            return bool(v)
        except Exception:
            return False

    @field_validator("energy_curve", "novelty", mode="before")
    @classmethod
    def _enum_default(cls, v, info):
        defaults = {"energy_curve": "flat", "novelty": "balanced"}
        allowed = {"energy_curve": {"flat", "build", "wind_down"},
                   "novelty": {"familiar", "balanced", "deep_cuts"}}
        name = info.field_name
        if v is None:
            return defaults[name]
        s = str(v).strip().lower().replace("-", "_").replace(" ", "_")
        if s in {"", "null", "none"}:
            return defaults[name]
        # tolerate near-misses like "winddown", "deepcuts"
        squashed = s.replace("_", "")
        for ok in allowed[name]:
            if s == ok or squashed == ok.replace("_", ""):
                return ok
        return defaults[name]

    @field_validator("rationale", mode="before")
    @classmethod
    def _rationale(cls, v):
        return _CONTROL.sub(" ", str(v or ""))[:240]

    @model_validator(mode="after")
    def _coherence(self):
        notes: list[str] = []
        if self.era_start and self.era_end and self.era_start > self.era_end:
            self.era_start, self.era_end = self.era_end, self.era_start
            notes.append("era bounds were inverted; swapped")
        if self.tempo_min and self.tempo_max and self.tempo_min > self.tempo_max:
            self.tempo_min, self.tempo_max = self.tempo_max, self.tempo_min
            notes.append("tempo bounds were inverted; swapped")
        for fname in ("genres_or_moods", "seed_artists", "seed_tracks",
                      "exclude_artists"):
            vals = getattr(self, fname)
            flagged = [v for v in vals if _SUSPICIOUS.search(v)]
            if flagged:
                setattr(self, fname, [v for v in vals if v not in flagged])
                notes.append(f"dropped {len(flagged)} instruction-like term(s) "
                             f"from {fname}")
        if _SUSPICIOUS.search(self.rationale):
            self.rationale = "[rationale withheld: instruction-like text detected]"
            notes.append("rationale contained instruction-like text")
        self.violations = notes
        return self

    # ---- convenience -----------------------------------------------------
    def text_query(self) -> str:
        """The lexical query handed to BM25."""
        return " ".join(self.genres_or_moods + self.seed_artists + self.seed_tracks)

    def is_empty(self) -> bool:
        return not (self.genres_or_moods or self.seed_artists or self.seed_tracks
                    or self.era_start or self.target_energy is not None)


JSON_SCHEMA_HINT = """{
  "genres_or_moods": ["short genre or mood words, e.g. indie, shoegaze, rainy, study"],
  "seed_artists": ["artist names explicitly mentioned"],
  "seed_tracks": ["track titles explicitly mentioned"],
  "exclude_artists": ["artists the user asked to avoid"],
  "era_start": 1995, "era_end": 2005,
  "target_energy": 0.35, "target_valence": 0.30, "target_danceability": null,
  "tempo_min": null, "tempo_max": null,
  "energy_curve": "flat" | "build" | "wind_down",
  "instrumental_only": false,
  "novelty": "familiar" | "balanced" | "deep_cuts",
  "n_tracks": 25,
  "rationale": "one sentence, for the UI"
}"""
