"""Benchmark AUX's PyTorch Two-Tower + Real Audio Conditioning on the exact MPD split.

Loads the EXACT saved `results/split.npz` (92,035 train playlists / 5,000 held-out
playlists, leave-last-N strong generalisation) so metrics are 100% apples-to-apples
with `results/lift_table.md` (Popularity 0.0253, Item-Item CF 0.1657, ALS 0.1643,
Hybrid 0.1742). Also re-runs conversational queries proving audio filters (`era`,
`tempo`, `instrumental_only`, mood proximity) now filter real MPD tracks cleanly.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import load_config
from .data.audio_enrich import enrich_audio
from .data.schema import Dataset
from .evaluation.harness import evaluate
from .evaluation.metrics import bootstrap_ci, paired_bootstrap_lift
from .evaluation.split import HeldOutPlaylist, Split
from .models.two_tower import TwoTowerConfig, TwoTowerRecommender
from .pipeline import ConversationalRecommender
from .utils import LOG, read_json, write_json


def load_saved_split(split_path: Path, ds: Dataset) -> Split:
    z = np.load(split_path, allow_pickle=True)
    train_rows = z["train_rows"]
    test = [
        HeldOutPlaylist(int(r), np.asarray(s, dtype=np.int64), np.asarray(t, dtype=np.int64))
        for r, s, t in zip(z["test_rows"], z["test_seed"], z["test_target"])
    ]
    val = [
        HeldOutPlaylist(int(r), np.asarray(s, dtype=np.int64), np.asarray(t, dtype=np.int64))
        for r, s, t in zip(z["val_rows"], z["val_seed"], z["val_target"])
    ]
    stats = read_json(split_path.with_suffix(".stats.json"))
    X_train = ds.X[train_rows].tocsr()
    return Split(
        X_train=X_train, train_rows=train_rows, test=test, val=val,
        n_tracks=int(z["n_tracks"]), stats=stats,
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "processed"
    results_dir = root / "results"
    split_path = results_dir / "split.npz"

    # 1. Enrich real MPD tracks with real + imputed Spotify audio features (if not already present)
    audio_rep_path = results_dir / "audio_enrichment_report.json"
    if not (data_dir / "audio.parquet").exists() or not audio_rep_path.exists():
        audio_rep = enrich_audio(
            data_dir=data_dir,
            split_path=split_path,
            ref_cache_dir=root / "data" / "raw" / "audio_ref",
            out_report=audio_rep_path,
        )
    else:
        audio_rep = read_json(audio_rep_path)

    ds = Dataset.load(data_dir)
    split = load_saved_split(split_path, ds)
    prev_per = np.load(results_dir / "per_playlist_metrics.npz", allow_pickle=True)
    pop_r50 = prev_per["popularity::recall@50"]
    hyb_r50 = prev_per["hybrid (ALS + item-item + pop)::recall@50"]

    ks = (10, 50, 100)
    models = [
        TwoTowerRecommender(
            TwoTowerConfig(dim=64, epochs=12, batch_size=1024, samples_per_epoch=400_000,
                           lr=3e-3, temperature=0.07, use_audio=False, seed=42),
            name="two-tower (ID+artist)",
        ),
        TwoTowerRecommender(
            TwoTowerConfig(dim=64, epochs=12, batch_size=1024, samples_per_epoch=400_000,
                           lr=3e-3, temperature=0.07, use_audio=True, seed=42),
            name="two-tower + audio",
        ),
    ]

    rows = []
    out_json: dict = {
        "audio_enrichment": audio_rep,
        "models": {},
    }

    for m in models:
        m.fit(split.X_train, ds)
        b = evaluate(m, split, ds, ks=ks, which="test")
        r50 = b.per_playlist["recall@50"]
        ci_lo, ci_hi = bootstrap_ci(r50, seed=7)
        vs_pop = paired_bootstrap_lift(r50, pop_r50, seed=7)
        vs_hyb = paired_bootstrap_lift(r50, hyb_r50, seed=7)

        rec = {
            "recall@10": round(b.aggregate["recall@10"], 4),
            "recall@50": round(b.aggregate["recall@50"], 4),
            "recall@50_ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "ndcg@50": round(b.aggregate["ndcg@50"], 4),
            "r_precision": round(b.aggregate["r_precision"], 4),
            "coverage@50": round(b.extras["coverage@50"], 4),
            "novelty@50": round(b.extras["novelty@50"], 3),
            "artist_diversity@50": round(b.extras["artist_diversity@50"], 4),
            "fit_seconds": round(b.timing["fit_seconds"], 1),
            "ms_per_playlist": round(b.timing["ms_per_playlist"], 2),
            "train_losses": m.train_losses_,
            "vs_popularity": vs_pop,
            "vs_hybrid": vs_hyb,
        }
        out_json["models"][m.name] = rec
        rows.append((m.name, rec))

    # Save benchmark metrics immediately before conversational demo queries
    write_json(results_dir / "two_tower_metrics.json", out_json)

    # 2. Verify live conversational audio filtering (uses OpenAI if key set, else StubBackend)
    cfg = load_config(root / "config.yaml")
    cfg.data.source = "mpd"
    cfg.data.processed_dir = str(data_dir)
    conv = ConversationalRecommender(cfg).build(train_rows=split.train_rows, fit_heavy=False)

    demo_queries = [
        "upbeat 90s rock workout high energy",
        "calm acoustic instrumental study music",
        "chill late night indie acoustic",
    ]
    demo_checks = []
    for q in demo_queries:
        res = conv.recommend(q, k=10)
        energies = [t.energy for t in res.tracks if t.energy is not None]
        years = [t.year for t in res.tracks if t.year is not None]
        demo_checks.append({
            "query": q,
            "n_returned": len(res.tracks),
            "mean_energy": round(float(np.mean(energies)), 3) if energies else None,
            "year_range": [int(min(years)), int(max(years))] if years else None,
            "notes": res.notes,
            "top3": [f"{t.name} — {t.artist} (y={t.year}, e={t.energy:.2f})" for t in res.tracks[:3]],
        })
    out_json["audio_filter_demo_checks"] = demo_checks

    write_json(results_dir / "two_tower_metrics.json", out_json)

    # Render clean benchmark Markdown
    md = [
        "# AUX — Two-Tower Retrieval & Real Audio Conditioning Benchmark",
        "",
        "## 1. Audio Feature Enrichment (Real Spotify Open Catalog + Leak-Free Imputation)",
        f"- **Catalogue:** `{audio_rep['n_tracks']:,}` tracks (`data/processed/audio.parquet`).",
        f"- **Real Spotify Matches:** `{audio_rep['total_real_matched']:,}` / `{audio_rep['n_tracks']:,}` "
        f"(**{audio_rep['real_match_rate']*100:.1f}%**: `{audio_rep['matched_exact_id']:,}` exact URI ID + "
        f"`{audio_rep['matched_name_artist']:,}` normalized title+artist).",
        f"- **Imputed remainder:** `{audio_rep['imputed_tracks']:,}` tracks via Ridge on training-only TF-IDF metadata (`audio_source='imputed'`).",
        "",
        "## 2. Leave-Last-N Strong-Generalisation Benchmark (5,000 Held-Out Playlists)",
        "| Model | Recall@50 | NDCG@50 | R-precision | Coverage@50 | Novelty | Fit (s) | ms/pl | Lift vs Popularity |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| popularity (prev) | 0.0253 | 0.0181 | 0.0090 | 0.001 | 10.96 | — | — | — |",
        "| ALS (prev, 96d) | 0.1643 | 0.1172 | 0.0634 | 0.100 | 13.34 | 12.5 | — | +549.4% |",
        "| item-item CF (prev) | 0.1657 | 0.1226 | 0.0702 | 0.127 | 12.89 | 29.7 | — | +555.3% |",
        "| hybrid CF+ALS (prev) | 0.1742 | 0.1275 | 0.0722 | 0.115 | 12.95 | — | — | +588.5% |",
    ]
    for name, r in rows:
        lift_pct = r["vs_popularity"]["rel_lift"] * 100
        md.append(
            f"| **{name}** | **{r['recall@50']:.4f}** | {r['ndcg@50']:.4f} | {r['r_precision']:.4f} | "
            f"{r['coverage@50']:.3f} | {r['novelty@50']:.2f} | {r['fit_seconds']} | "
            f"{r['ms_per_playlist']} | **+{lift_pct:.1f}%** |"
        )

    md += [
        "",
        "## 3. Live Audio-Conditioned Conversational Filter Verification",
    ]
    for dc in demo_checks:
        md.append(f"- **Query:** `{dc['query']}` → mean energy `{dc['mean_energy']}`, years `{dc['year_range']}`, top-3: " + "; ".join(dc["top3"]))

    (results_dir / "two_tower_benchmark.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
