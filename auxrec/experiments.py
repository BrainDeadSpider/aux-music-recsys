"""The offline experiment: build → split → ladder of models → lift table.

The ladder is deliberately ordered from "costs nothing" to "costs the most", and
each rung has to justify itself against the one below it:

    random  →  popularity  →  artist-popularity  →  item-item CF  →  ALS  →  hybrid

``random`` is the harness's sanity check.  ``popularity`` is the baseline every
claim is quoted against.  ``artist-popularity`` is the trivial content rule a
sceptical interviewer will name.  Everything above must beat all three.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import Config, load_config
from .data.build import build_dataset
from .data.schema import Dataset
from .evaluation.harness import evaluate
from .evaluation.report import write_results
from .evaluation.split import Split, make_split
from .models.als import ALSRecommender
from .models.base import RandomRecommender
from .models.hybrid import Component, HybridRecommender
from .models.item_item import ItemItemCF
from .models.popularity import ArtistPopularityRecommender, PopularityRecommender
from .utils import LOG, RunManifest, ensure_dir, set_seed, timed, write_json

DATASET_NOTES = {
    "synthetic": (
        "⚠️ **SYNTHETIC DATA.** These numbers demonstrate that the pipeline is "
        "correct, not that the model is good. They must never appear on a CV or in "
        "a README as results. Run `make real` on the Million Playlist Dataset to "
        "produce quotable numbers — see docs/RUNBOOK.md."
    ),
    "mpd": (
        "Spotify **Million Playlist Dataset** (Kaggle mirror of the AIcrowd release; "
        "the official download closed). Real playlists, real co-listening structure."
    ),
}


def run_offline(cfg: Config | None = None, force_rebuild: bool = False,
                fast: bool = False, tune: bool = False) -> dict:
    cfg = cfg or load_config()
    set_seed(cfg.seed)
    out = ensure_dir(cfg.reports)
    RunManifest.create(cfg).save(out / "run_manifest.json")

    ds = build_dataset(cfg, force=force_rebuild)
    split = make_split(ds, cfg)
    split.save(out / "split.npz")

    ks = tuple(int(k) for k in cfg.evaluation.k_values)
    primary_k = int(cfg.evaluation.primary_k)

    models: list = [
        RandomRecommender(seed=cfg.seed),
        PopularityRecommender(),
        ArtistPopularityRecommender(),
        ItemItemCF(cfg.item_item),
    ]
    als = ALSRecommender(cfg.als, seed=cfg.seed)
    models.append(als)

    bundles = []
    fitted: dict[str, object] = {}
    for m in models:
        with timed(f"fit {m.name}"):
            m.fit(split.X_train, ds)
        fitted[m.name] = m
        bundles.append(evaluate(m, split, ds, ks=ks))

    # ---- hybrid over the two collaborative signals ------------------------
    if not fast:
        comps = [
            Component("ALS", fitted["ALS"], cfg.hybrid.w_als),
            Component("item-item CF", fitted["item-item CF"], cfg.hybrid.w_item_item),
            Component("popularity", fitted["popularity"], cfg.hybrid.w_popularity),
        ]
        if tune and split.val:
            from .models.hybrid import tune_weights
            tune_weights(
                comps, split, ds,
                grid={"ALS": [0.6, 1.0, 1.4],
                      "item-item CF": [0.2, 0.6, 1.0],
                      "popularity": [0.0, 0.1, 0.25]},
                metric=f"recall@{primary_k}", primary_k=primary_k)
        hyb = HybridRecommender(comps, cfg.hybrid)
        hyb.n_items = ds.n_tracks
        hyb.name = "hybrid (ALS + item-item + pop)"
        bundles.append(evaluate(hyb, split, ds, ks=ks))

    note = DATASET_NOTES.get(cfg.data.source, "")
    paths = write_results(bundles, baseline_name="popularity", split=split,
                          out_dir=out, primary_k=primary_k, dataset_note=note,
                          extra={"als_backend": getattr(als, "backend_used_", ""),
                                 "data_source": cfg.data.source})

    summary = _summarise(bundles, primary_k, split, cfg)
    write_json(out / "summary.json", summary)
    LOG.info("wrote %s", paths["markdown"])
    return summary


def _summarise(bundles, primary_k: int, split: Split, cfg: Config) -> dict:
    from .evaluation.metrics import paired_bootstrap_lift

    base = next(b for b in bundles if b.name == "popularity")
    key = f"recall@{primary_k}"
    best = max((b for b in bundles if b.name not in {"random", "popularity"}),
               key=lambda b: b.aggregate[key])
    lp = paired_bootstrap_lift(best.per_playlist[key], base.per_playlist[key], seed=7)
    return {
        "data_source": cfg.data.source,
        "primary_metric": key,
        "n_test_playlists": len(split.test),
        "n_train_playlists": int(split.train_rows.size),
        "n_tracks": split.n_tracks,
        "n_train_interactions": int(split.X_train.nnz),
        "reachable_ceiling": split.stats["reachable_ceiling"],
        "baseline": {"name": "popularity", "value": base.aggregate[key]},
        "best_model": {"name": best.name, "value": best.aggregate[key],
                       "ndcg": best.aggregate[f"ndcg@{primary_k}"],
                       "r_precision": best.aggregate["r_precision"]},
        "lift_vs_popularity": lp,
        "all_models": {b.name: b.aggregate[key] for b in bundles},
    }
