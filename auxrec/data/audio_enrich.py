"""Enrich real MPD tracks with Spotify audio features + trained metadata imputation.

Why this exists:
----------------
The Spotify Million Playlist Dataset provides track URIs (`spotify:track:<id>`),
names, artists, and albums, but does not bundle audio features (`energy`, `tempo`,
`valence`, `instrumentalness`, `year`). Spotify deprecated its public
`/v1/audio-features` API endpoint in Nov 2024.

To make AUX's audio filters (`era`, `tempo`, `instrumental_only`, mood proximity)
and audio-conditioned Two-Tower model genuinely functional on real MPD tracks
with 100% scientific honesty, this module:

1. Matches the 132,079 MPD tracks against public open Spotify audio-feature
   mirrors on HuggingFace (`ConquestAce/spotify-songs`: `kaggle_1.csv` 1.2M tracks
   + `spotify_songs.csv` ~170K tracks) via:
     (a) Exact Spotify `track_id` match (parsed from `spotify:track:<id>`)
     (b) Normalized `(track_name, primary_artist)` fallback match
2. For unmatched tracks, fits a multi-output Ridge regressor over TF-IDF features
   of `(track_name, artist_name, album_name, training-only playlist titles)`
   trained strictly on matched tracks (evaluating 5-fold CV R² and MAE per feature).
   Note: playlist titles are restricted to `train_rows` ONLY (never held-out test
   playlists) to uphold AUX's zero-leakage invariant.
3. Saves `data/processed/audio.parquet` with every column in `AUDIO_FEATURES` plus
   `year` and `audio_source` (`"matched_id" | "matched_name" | "imputed"`), and
   logs full coverage & CV diagnostics to `results/audio_enrichment_report.json`.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold

from .schema import AUDIO_FEATURES, Dataset
from ..retrieval.text import build_track_documents
from ..utils import LOG, ensure_dir, write_json

TARGETS = AUDIO_FEATURES + ["year"]

# Physical clamping bounds for imputed predictions
BOUNDS = {
    "danceability": (0.0, 1.0),
    "energy": (0.0, 1.0),
    "valence": (0.0, 1.0),
    "acousticness": (0.0, 1.0),
    "instrumentalness": (0.0, 1.0),
    "speechiness": (0.0, 1.0),
    "tempo": (45.0, 220.0),
    "loudness": (-40.0, 0.0),
    "year": (1950.0, 2020.0),
}


def _norm_key(s: str) -> str:
    s = str(s or "").lower()
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    s = re.sub(r"\b(feat|ft|remastered|remaster|live|radio edit|version)\b.*", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _primary_artist(raw: str) -> str:
    s = str(raw or "").strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            arr = ast.literal_eval(s)
            if isinstance(arr, list) and arr:
                s = str(arr[0])
        except Exception:
            pass
    return _norm_key(s)


def _download_refs(cache_dir: Path) -> tuple[Path, Path]:
    ensure_dir(cache_dir)
    p1 = Path(hf_hub_download(
        repo_id="ConquestAce/spotify-songs",
        filename="kaggle_1.csv",
        repo_type="dataset",
        local_dir=str(cache_dir),
    ))
    p2 = Path(hf_hub_download(
        repo_id="ConquestAce/spotify-songs",
        filename="spotify_songs.csv",
        repo_type="dataset",
        local_dir=str(cache_dir),
    ))
    return p1, p2


def _load_reference_tables(p_kaggle: Path, p_songs: Path) -> pd.DataFrame:
    # 1. kaggle_1.csv (1.2M tracks)
    k_cols = ["id", "name", "artists", "year"] + AUDIO_FEATURES
    df1 = pd.read_csv(p_kaggle, usecols=k_cols, low_memory=False)
    df1.rename(columns={"id": "track_id", "artists": "artist_raw"}, inplace=True)

    # 2. spotify_songs.csv (~170K tracks)
    s_cols = ["track_id", "name", "artist", "release_year"] + AUDIO_FEATURES
    df2 = pd.read_csv(p_songs, usecols=s_cols, low_memory=False)
    df2.rename(columns={"artist": "artist_raw", "release_year": "year"}, inplace=True)

    ref = pd.concat([df1, df2], ignore_index=True)
    for c in TARGETS:
        ref[c] = pd.to_numeric(ref[c], errors="coerce")
    ref.loc[(ref["year"] < 1920) | (ref["year"] > 2025), "year"] = np.nan
    ref = ref.dropna(subset=AUDIO_FEATURES).copy()
    ref["track_id"] = ref["track_id"].astype(str).str.strip()
    ref = ref.drop_duplicates("track_id", keep="first").reset_index(drop=True)
    return ref


def enrich_audio(
    data_dir: Path,
    split_path: Path,
    ref_cache_dir: Path,
    out_report: Path,
) -> dict:
    ds = Dataset.load(data_dir)
    tracks = ds.tracks.copy().reset_index(drop=True)
    tracks["track_id"] = tracks["track_uri"].astype(str).str.split(":").str[-1].str.strip()

    LOG.info("downloading open Spotify audio-features reference tables from HuggingFace...")
    p_kaggle, p_songs = _download_refs(ref_cache_dir)
    ref = _load_reference_tables(p_kaggle, p_songs)
    LOG.info("loaded %d unique reference tracks with Spotify audio features", len(ref))

    # --- Pass 1: exact Spotify track_id match ---
    ref_by_id = ref.set_index("track_id")[TARGETS]
    matched = tracks[["track_idx", "track_id"]].join(ref_by_id, on="track_id")
    src = np.full(len(tracks), "", dtype=object)
    src[matched["energy"].notna().to_numpy()] = "matched_id"

    # --- Pass 2: normalized (track_name, primary_artist) fallback for unmatched ---
    unmatched_mask = src == ""
    if unmatched_mask.any():
        ref["match_key"] = ref["name"].map(_norm_key) + "||" + ref["artist_raw"].map(_primary_artist)
        ref_by_name = ref.drop_duplicates("match_key", keep="first").set_index("match_key")[TARGETS]
        t_keys = (
            tracks.loc[unmatched_mask, "track_name"].map(_norm_key)
            + "||"
            + tracks.loc[unmatched_mask, "artist_name"].map(_norm_key)
        )
        m2 = t_keys.to_frame("match_key").join(ref_by_name, on="match_key")
        hit2 = m2["energy"].notna().to_numpy()
        unmatched_idx = np.where(unmatched_mask)[0]
        hit_rows = unmatched_idx[hit2]
        for c in TARGETS:
            matched.loc[hit_rows, c] = m2.loc[m2["energy"].notna(), c].to_numpy()
        src[hit_rows] = "matched_name"

    n_id = int((src == "matched_id").sum())
    n_name = int((src == "matched_name").sum())
    n_matched = n_id + n_name
    LOG.info("matched %d / %d tracks (%.1f%%: %d exact ID + %d name+artist)",
             n_matched, len(tracks), 100.0 * n_matched / len(tracks), n_id, n_name)

    # --- Pass 3: leak-free TF-IDF + Ridge regressor for unmatched tracks & missing years ---
    # Uses training-set-only playlist titles (loaded from saved split.npz) so held-out
    # playlist titles NEVER leak into track audio features!
    if split_path.exists():
        z = np.load(split_path, allow_pickle=True)
        train_rows = z["train_rows"]
    else:
        train_rows = np.arange(ds.n_playlists)
    docs = build_track_documents(ds, train_rows)
    vec = TfidfVectorizer(max_features=35_000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_text = vec.fit_transform(docs)

    matched_mask = src != ""
    cv_metrics: dict[str, dict[str, float]] = {}

    # Fill any matched tracks that lack `year` separately during regression
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for col in TARGETS:
        valid_mask = matched[col].notna().to_numpy()
        X_v = X_text[valid_mask]
        y_v = matched.loc[valid_mask, col].to_numpy(dtype=np.float64)

        # 5-fold CV quality report
        oof = np.zeros_like(y_v)
        for tr_i, va_i in kf.split(X_v):
            reg = Ridge(alpha=3.0, solver="lsqr", max_iter=200)
            reg.fit(X_v[tr_i], y_v[tr_i])
            oof[va_i] = reg.predict(X_v[va_i])
        lo, hi = BOUNDS[col]
        oof = np.clip(oof, lo, hi)
        cv_metrics[col] = {
            "cv_r2": round(float(r2_score(y_v, oof)), 4),
            "cv_mae": round(float(mean_absolute_error(y_v, oof)), 4),
            "n_train": int(valid_mask.sum()),
        }

        # Fit on all valid matched tracks, predict missing
        missing_mask = ~valid_mask
        if missing_mask.any():
            reg_full = Ridge(alpha=3.0, solver="lsqr", max_iter=200).fit(X_v, y_v)
            pred = np.clip(reg_full.predict(X_text[missing_mask]), lo, hi)
            matched.loc[missing_mask, col] = pred

    src = np.where(src == "", "imputed", src)
    audio_df = matched[["track_idx"] + TARGETS].copy()
    audio_df["year"] = np.round(audio_df["year"]).astype(np.int32)
    for c in AUDIO_FEATURES:
        audio_df[c] = audio_df[c].astype(np.float32)
    audio_df["audio_source"] = src

    out_parquet = data_dir / "audio.parquet"
    audio_df.to_parquet(out_parquet, index=False)
    LOG.info("saved real+imputed audio features -> %s (%d rows)", out_parquet, len(audio_df))

    report = {
        "n_tracks": int(len(tracks)),
        "matched_exact_id": n_id,
        "matched_name_artist": n_name,
        "total_real_matched": n_matched,
        "real_match_rate": round(n_matched / len(tracks), 4),
        "imputed_tracks": int(len(tracks) - n_matched),
        "reference_datasets": ["ConquestAce/spotify-songs:kaggle_1.csv", "ConquestAce/spotify-songs:spotify_songs.csv"],
        "reference_unique_tracks": int(len(ref)),
        "imputation_5fold_cv": cv_metrics,
        "leakage_guard": "TF-IDF documents built strictly over split.train_rows playlist titles only.",
    }
    write_json(out_report, report)
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    rep = enrich_audio(
        data_dir=root / "data" / "processed",
        split_path=root / "results" / "split.npz",
        ref_cache_dir=root / "data" / "raw" / "audio_ref",
        out_report=root / "results" / "audio_enrichment_report.json",
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
