"""Small shared utilities: logging, timing, determinism, artifact IO."""
from __future__ import annotations

import json
import logging
import os
import random
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

_LOG_FORMAT = "%(asctime)s  %(levelname)-7s %(name)-22s %(message)s"


def get_logger(name: str = "auxrec") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(os.environ.get("AUX_LOG_LEVEL", "INFO").upper())
        logger.propagate = False
    return logger


LOG = get_logger()


def set_seed(seed: int) -> None:
    """Seed every RNG we touch. Determinism is a claim we want to be able to make."""
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    os.environ["PYTHONHASHSEED"] = str(seed)


@contextmanager
def timed(label: str, logger: logging.Logger | None = None) -> Iterator[dict]:
    """Context manager that logs and records wall-clock seconds."""
    log = logger or LOG
    box: dict[str, float] = {}
    t0 = time.perf_counter()
    log.info("▶ %s", label)
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - t0
        log.info("✔ %s — %.2fs", label, box["seconds"])


def ensure_dir(p: str | Path) -> Path:
    path = Path(p)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: str | Path, obj: Any) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(json.dumps(obj, indent=2, default=_json_default))
    return p


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "nogit"


@dataclass
class RunManifest:
    """Everything needed to say 'this number came from exactly this run'."""
    started_at: str
    git_sha: str
    seed: int
    python: str
    config: dict

    @classmethod
    def create(cls, cfg) -> "RunManifest":
        return cls(
            started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
            git_sha=git_sha(),
            seed=cfg.seed,
            python=sys.version.split()[0],
            config=cfg.to_dict(),
        )

    def save(self, path: str | Path) -> Path:
        return write_json(path, self.__dict__)


def human_int(n: float) -> str:
    n = float(n)
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.1f}{unit}"
    return f"{int(n)}"


def fmt_pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"
