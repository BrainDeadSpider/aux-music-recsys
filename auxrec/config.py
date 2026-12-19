"""Configuration for AUX.

One dataclass tree, loaded from ``config.yaml``.  Every experiment knob lives
here so that a run is reproducible from (config file + git sha + seed).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict, fields, is_dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# sections
# --------------------------------------------------------------------------- #
@dataclass
class DataCfg:
    source: str = "synthetic"          # "synthetic" | "mpd"
    raw_dir: str = "data/raw"          # where MPD slice JSONs live
    processed_dir: str = "data/processed"
    n_playlists: int = 100_000         # cap on playlists loaded from MPD
    min_track_count: int = 5           # drop tracks seen in < N playlists
    min_playlist_len: int = 5          # drop playlists shorter than this
    max_playlist_len: int = 250        # MPD's own cap
    audio_features_csv: str = ""       # optional Kaggle audio-features snapshot
    # synthetic generator only
    synth_playlists: int = 30_000
    synth_tracks: int = 40_000
    synth_artists: int = 4_000


@dataclass
class SplitCfg:
    seed: int = 20260810
    n_test_playlists: int = 5_000
    n_val_playlists: int = 2_000
    min_len_for_test: int = 15         # need enough tracks to seed AND hold out
    holdout_frac: float = 0.30         # fraction of each test playlist held out
    max_holdout: int = 20              # cap on ground-truth size
    min_seed: int = 3                  # never seed with fewer than this


@dataclass
class ItemItemCfg:
    top_k_neighbours: int = 200
    shrinkage: float = 20.0
    popularity_damping: float = 0.5    # alpha in c_ij / (c_i^a * c_j^(1-a))
    block_size: int = 1_200          # memory knob: dense-ish co-occurrence block


@dataclass
class ALSCfg:
    backend: str = "implicit"          # "implicit" | "numpy"
    factors: int = 96
    regularization: float = 0.05
    alpha: float = 40.0                # confidence scaling, c = 1 + alpha*r
    iterations: int = 18
    use_native: bool = True
    num_threads: int = 0               # 0 = all cores


@dataclass
class ContentCfg:
    svd_components: int = 128
    min_df: int = 2
    max_features: int = 200_000


@dataclass
class HybridCfg:
    # weights over z-scored component scores
    w_als: float = 1.0
    w_item_item: float = 0.6
    w_bm25: float = 0.35
    w_popularity: float = 0.10
    candidate_pool: int = 1_500        # rerank depth


@dataclass
class EvalCfg:
    k_values: tuple[int, ...] = (10, 50, 100)
    primary_k: int = 50
    report_dir: str = "results"


@dataclass
class LLMCfg:
    provider: str = "anthropic"
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 1024
    temperature: float = 0.0
    # USD per million tokens; edit to match your account's current rates
    price_in_per_mtok: float = 3.0
    price_out_per_mtok: float = 15.0
    trace_path: str = "results/llm_trace.jsonl"
    offline_stub: bool = False         # forced True when no API key present


@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    split: SplitCfg = field(default_factory=SplitCfg)
    item_item: ItemItemCfg = field(default_factory=ItemItemCfg)
    als: ALSCfg = field(default_factory=ALSCfg)
    content: ContentCfg = field(default_factory=ContentCfg)
    hybrid: HybridCfg = field(default_factory=HybridCfg)
    evaluation: EvalCfg = field(default_factory=EvalCfg)
    llm: LLMCfg = field(default_factory=LLMCfg)
    seed: int = 20260810

    # ---- paths -----------------------------------------------------------
    @property
    def processed(self) -> Path:
        return (REPO_ROOT / self.data.processed_dir).resolve()

    @property
    def raw(self) -> Path:
        return (REPO_ROOT / self.data.raw_dir).resolve()

    @property
    def reports(self) -> Path:
        return (REPO_ROOT / self.evaluation.report_dir).resolve()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def _coerce(dc_type, blob: dict[str, Any]):
    """Build a dataclass from a dict, recursing into nested dataclasses."""
    kwargs = {}
    for f in fields(dc_type):
        if f.name not in blob:
            continue
        val = blob[f.name]
        if is_dataclass(f.type) if not isinstance(f.type, str) else False:
            kwargs[f.name] = _coerce(f.type, val)
        else:
            kwargs[f.name] = val
    return dc_type(**kwargs)


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load config.yaml if present (and PyYAML is installed), else defaults.

    Missing PyYAML is not fatal: a tiny flat-YAML parser handles the subset we
    write, so the repo runs on a bare numpy/scipy install.
    """
    cfg = Config()
    p = Path(path) if path else REPO_ROOT / "config.yaml"
    if not p.exists():
        return cfg
    blob = _read_yaml_ish(p)
    section_map = {
        "data": DataCfg, "split": SplitCfg, "item_item": ItemItemCfg,
        "als": ALSCfg, "content": ContentCfg, "hybrid": HybridCfg,
        "evaluation": EvalCfg, "llm": LLMCfg,
    }
    for key, dc in section_map.items():
        if key in blob and isinstance(blob[key], dict):
            merged = asdict(getattr(cfg, key))
            merged.update(blob[key])
            merged = {k: v for k, v in merged.items() if k in {f.name for f in fields(dc)}}
            setattr(cfg, key, dc(**merged))
    if "seed" in blob:
        cfg.seed = int(blob["seed"])
    return cfg


def _read_yaml_ish(p: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
        return yaml.safe_load(p.read_text()) or {}
    except Exception:
        pass
    # Minimal two-level YAML parser: `section:` then two-space `key: value`.
    out: dict[str, Any] = {}
    section: str | None = None
    for line in p.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        stripped = line.rstrip()
        if not stripped.startswith(" "):
            key = stripped.split(":", 1)[0].strip()
            rest = stripped.split(":", 1)[1].strip() if ":" in stripped else ""
            if rest:
                out[key] = _atom(rest)
                section = None
            else:
                section = key
                out[section] = {}
        elif section is not None and ":" in stripped:
            k, v = stripped.split(":", 1)
            out[section][k.strip()] = _atom(v.strip())
    return out


def _atom(s: str):
    s = s.split(" #", 1)[0].strip().strip('"').strip("'")
    if s.lower() in {"true", "false"}:
        return s.lower() == "true"
    if s.lower() in {"null", "none", "~", ""}:
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return tuple(_atom(x) for x in inner.split(",")) if inner else ()
    return s
