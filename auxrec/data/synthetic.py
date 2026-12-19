"""A synthetic, MPD-*shaped* dataset.

Why this exists
---------------
The real Million Playlist Dataset is a multi-GB Kaggle download.  Development,
unit tests and CI must not depend on it, but they must exercise *exactly* the
same code path.  So this module emits the identical ``Dataset`` object: same
columns, same CSR shape, same ``track_order`` semantics, plus audio features.

What it deliberately reproduces from real playlist data
-------------------------------------------------------
1. **Power-law popularity** — a small head of tracks dominates.  Without this a
   popularity baseline is trivially weak and every model looks good.
2. **Latent topical structure** (genres / artists / eras) — this is the signal
   collaborative filtering is supposed to find.  If a synthetic set has no
   latent structure, CF cannot beat popularity and the harness looks broken
   when it is in fact correct.
3. **Artist repetition within a playlist** — real playlists revisit artists.
4. **Long-tail playlist lengths** — lognormal, clipped to MPD's 5..250.

What it cannot reproduce
------------------------
Real taste. Numbers measured here are engineering-correctness evidence only and
**must never go on a CV**; see docs/RUNBOOK.md for the real-data run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..utils import LOG, timed
from .schema import AUDIO_FEATURES, Dataset, build_csr

GENRES = [
    "indie rock", "lo-fi hip hop", "synthwave", "bollywood pop", "jazz",
    "techno", "acoustic folk", "trap", "classical piano", "punjabi hip hop",
    "ambient", "disco funk", "metalcore", "r&b soul", "reggaeton",
    "shoegaze", "afrobeats", "country", "drum and bass", "carnatic fusion",
    "garage rock", "bedroom pop", "gospel", "psytrance",
]

# per-genre audio centroids: danceability, energy, valence, acousticness,
#                            instrumentalness, speechiness, tempo, loudness
_CENTROIDS = {
    "indie rock":      (.52, .68, .48, .18, .07, .05, 122, -7.0),
    "lo-fi hip hop":   (.66, .34, .38, .58, .55, .07,  84, -12.0),
    "synthwave":       (.62, .74, .44, .05, .40, .04, 110, -6.5),
    "bollywood pop":   (.72, .78, .70, .22, .02, .06, 128, -5.5),
    "jazz":            (.50, .38, .52, .62, .35, .05, 112, -11.0),
    "techno":          (.80, .88, .35, .02, .70, .05, 132, -6.0),
    "acoustic folk":   (.44, .30, .46, .82, .06, .04,  98, -11.5),
    "trap":            (.84, .72, .38, .08, .01, .28, 140, -6.0),
    "classical piano": (.24, .14, .28, .95, .90, .04,  88, -18.0),
    "punjabi hip hop": (.82, .82, .68, .10, .01, .22, 100, -5.0),
    "ambient":         (.22, .16, .22, .78, .92, .04,  76, -19.0),
    "disco funk":      (.86, .80, .84, .10, .04, .05, 118, -7.5),
    "metalcore":       (.36, .96, .28, .01, .05, .09, 150, -4.0),
    "r&b soul":        (.68, .52, .56, .32, .03, .10,  94, -8.5),
    "reggaeton":       (.88, .78, .74, .12, .01, .15,  94, -5.5),
    "shoegaze":        (.42, .70, .32, .12, .35, .04, 118, -8.0),
    "afrobeats":       (.84, .74, .78, .18, .02, .12, 106, -6.5),
    "country":         (.56, .58, .60, .42, .02, .04, 120, -8.0),
    "drum and bass":   (.72, .92, .40, .02, .55, .06, 174, -5.5),
    "carnatic fusion": (.48, .52, .58, .58, .45, .05, 108, -10.0),
    "garage rock":     (.48, .84, .52, .08, .06, .06, 140, -5.5),
    "bedroom pop":     (.62, .44, .50, .48, .12, .05, 104, -10.0),
    "gospel":          (.52, .62, .72, .38, .02, .07,  92, -8.0),
    "psytrance":       (.70, .94, .32, .01, .82, .04, 145, -5.0),
}

_TRACK_WORDS_A = ["Midnight", "Golden", "Paper", "Neon", "Velvet", "Quiet", "Broken",
                  "Electric", "Sunday", "Crimson", "Hollow", "Amber", "Static",
                  "Marigold", "Winter", "Saltwater", "Copper", "Lantern", "Feral",
                  "Monsoon", "Chrome", "Barefoot", "Glass", "Wildflower"]
_TRACK_WORDS_B = ["Hours", "Rain", "Lights", "Bones", "Radio", "Highway", "Ghost",
                  "Letters", "Fever", "Ocean", "Machine", "Dreams", "Static",
                  "Kingdom", "Silence", "Mornings", "Signal", "Heartbeat",
                  "Weather", "Cassette", "Orbit", "Smoke", "Mirage", "Runaway"]
_ARTIST_A = ["The", "Young", "Little", "Neon", "Slow", "Wild", "Paper", "Deep",
             "Velvet", "Silver", "Half", "Night", "Gold", "Rust", "Blue"]
_ARTIST_B = ["Foxes", "Harbour", "Atlas", "Kites", "Rivers", "Mothers", "Cinema",
             "Tigers", "Anchors", "Bloom", "Circuit", "Cassini", "Orchard",
             "Static", "Pilots", "Monsoon", "Delta", "Choir"]
_MOOD_WORDS = ["late night", "rainy day", "sunday morning", "gym", "study",
               "road trip", "heartbreak", "focus", "party", "commute",
               "winter", "monsoon", "coding", "chill", "throwback", "hype"]


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def make_synthetic(cfg: Config) -> Dataset:
    """Generate a Dataset with genuine latent structure."""
    rng = _rng(cfg.seed)
    n_pl = int(cfg.data.synth_playlists)
    n_tr = int(cfg.data.synth_tracks)
    n_ar = int(cfg.data.synth_artists)

    with timed(f"synthesising {n_pl} playlists / {n_tr} tracks"):
        # ---- artists ----------------------------------------------------
        artist_genre = rng.integers(0, len(GENRES), size=n_ar)
        artist_era = rng.integers(1972, 2025, size=n_ar)
        artist_names = [
            f"{_ARTIST_A[rng.integers(len(_ARTIST_A))]} "
            f"{_ARTIST_B[rng.integers(len(_ARTIST_B))]}"
            + ("" if i % 7 else f" {rng.integers(2, 9)}")
            for i in range(n_ar)
        ]
        # artist prominence: Zipf-ish, so a few artists own the head
        artist_fame = rng.pareto(1.1, size=n_ar) + 1.0

        # ---- tracks -----------------------------------------------------
        track_artist = rng.choice(n_ar, size=n_tr,
                                  p=artist_fame / artist_fame.sum())
        track_genre = artist_genre[track_artist]
        track_year = np.clip(artist_era[track_artist] + rng.integers(-2, 6, n_tr),
                             1970, 2025)
        # within-artist popularity also power-law
        track_fame = artist_fame[track_artist] * (rng.pareto(1.3, size=n_tr) + 1.0)

        track_names = [
            f"{_TRACK_WORDS_A[rng.integers(len(_TRACK_WORDS_A))]} "
            f"{_TRACK_WORDS_B[rng.integers(len(_TRACK_WORDS_B))]}"
            + ("" if i % 5 else f" (feat. {artist_names[rng.integers(n_ar)]})")
            for i in range(n_tr)
        ]
        album_names = [f"{_TRACK_WORDS_A[rng.integers(len(_TRACK_WORDS_A))]} "
                       f"{_TRACK_WORDS_B[rng.integers(len(_TRACK_WORDS_B))]}"
                       for _ in range(n_tr)]

        # per-genre candidate pools + cumulative weights.
        # cumsum + searchsorted rather than rng.choice(p=...) because choice
        # rebuilds the alias table on every single call; this is ~50x faster and
        # the generator is otherwise the slowest part of a cold start.
        genre_tracks: list[np.ndarray] = []
        genre_cum: list[np.ndarray] = []
        for g in range(len(GENRES)):
            idx = np.flatnonzero(track_genre == g)
            if idx.size == 0:                    # keep every genre non-empty
                idx = rng.choice(n_tr, size=8, replace=False)
            w = track_fame[idx]
            genre_tracks.append(idx)
            genre_cum.append(np.cumsum(w / w.sum()))
        global_cum = np.cumsum(track_fame / track_fame.sum())

        def draw(pool_idx: np.ndarray, cum: np.ndarray, n: int) -> np.ndarray:
            return pool_idx[np.searchsorted(cum, rng.random(n))
                            .clip(0, pool_idx.size - 1)]

        artist_members = {a: np.flatnonzero(track_artist == a)
                          for a in np.unique(track_artist)}

        # ---- playlists ---------------------------------------------------
        rows: list[int] = []
        cols: list[int] = []
        pl_meta: list[dict] = []
        lo, hi = cfg.data.min_playlist_len, cfg.data.max_playlist_len

        for p in range(n_pl):
            length = int(np.clip(rng.lognormal(3.5, 0.7), lo, hi))
            g1 = int(rng.integers(len(GENRES)))
            mix = [g1]
            if rng.random() < 0.45:
                mix.append(int(rng.integers(len(GENRES))))
            era_center = int(rng.integers(1985, 2023))
            era_sigma = float(rng.uniform(4, 16))

            chosen: list[int] = []
            seen: set[int] = set()
            rounds = 0
            while len(chosen) < length and rounds < 12:
                rounds += 1
                need = (length - len(chosen)) * 3 + 8
                n_noise = int(rng.binomial(need, 0.20))       # global-popularity noise
                cand = [draw(np.arange(n_tr), global_cum, n_noise)] if n_noise else []
                rest = need - n_noise
                if len(mix) == 1:
                    cand.append(draw(genre_tracks[mix[0]], genre_cum[mix[0]], rest))
                else:
                    n1 = int(rng.binomial(rest, 0.72))
                    cand.append(draw(genre_tracks[mix[0]], genre_cum[mix[0]], n1))
                    cand.append(draw(genre_tracks[mix[1]], genre_cum[mix[1]], rest - n1))
                cands = rng.permutation(np.concatenate(cand))

                # era coherence: accept with a Gaussian kernel on release year
                keep_p = np.exp(-((track_year[cands] - era_center) ** 2)
                                / (2 * era_sigma ** 2))
                cands = cands[rng.random(cands.size) < keep_p]

                for t in cands:
                    t = int(t)
                    if t in seen:
                        continue
                    seen.add(t)
                    chosen.append(t)
                    # artist affinity: playlists revisit artists they already used
                    if rng.random() < 0.16 and len(chosen) < length:
                        sib = artist_members.get(int(track_artist[t]))
                        if sib is not None and sib.size > 1:
                            t2 = int(sib[rng.integers(sib.size)])
                            if t2 not in seen:
                                seen.add(t2)
                                chosen.append(t2)
                    if len(chosen) >= length:
                        break
            chosen = chosen[:length]

            if len(chosen) < lo:
                continue
            r = len(pl_meta)
            rows.extend([r] * len(chosen))
            cols.extend(chosen)
            mood = _MOOD_WORDS[int(rng.integers(len(_MOOD_WORDS)))]
            name = f"{mood} {GENRES[g1]}" if rng.random() < 0.6 else mood
            pl_meta.append({
                "playlist_idx": r,
                "pid": 1_000_000 + r,
                "name": name,
                "n_tracks": len(chosen),
                "track_order": np.asarray(chosen, dtype=np.int32),
            })

        n_pl_final = len(pl_meta)
        X = build_csr(rows, cols, n_pl_final, n_tr)

        # ---- drop rare tracks, remap to contiguous indices ---------------
        counts = np.asarray(X.sum(axis=0)).ravel()
        keep = np.flatnonzero(counts >= cfg.data.min_track_count)
        remap = -np.ones(n_tr, dtype=np.int64)
        remap[keep] = np.arange(keep.size)
        X = X[:, keep].tocsr()
        for m in pl_meta:
            o = remap[m["track_order"]]
            m["track_order"] = o[o >= 0].astype(np.int32)
            m["n_tracks"] = int(m["track_order"].size)

        tracks = pd.DataFrame({
            "track_idx": np.arange(keep.size, dtype=np.int32),
            "track_uri": [f"spotify:track:SYN{int(i):07d}" for i in keep],
            "track_name": [track_names[i] for i in keep],
            "artist_name": [artist_names[track_artist[i]] for i in keep],
            "album_name": [album_names[i] for i in keep],
            "n_playlists": np.asarray(X.sum(axis=0)).ravel().astype(np.int32),
        })

        # ---- audio features ----------------------------------------------
        audio_rows = []
        for new_i, old_i in enumerate(keep):
            c = _CENTROIDS[GENRES[track_genre[old_i]]]
            vals = []
            for f_i, v in enumerate(c):
                if AUDIO_FEATURES[f_i] == "tempo":
                    vals.append(float(np.clip(v + rng.normal(0, 9), 55, 200)))
                elif AUDIO_FEATURES[f_i] == "loudness":
                    vals.append(float(np.clip(v + rng.normal(0, 2.0), -30, 0)))
                else:
                    vals.append(float(np.clip(v + rng.normal(0, 0.10), 0, 1)))
            audio_rows.append([new_i, *vals, int(track_year[old_i])])
        audio = pd.DataFrame(audio_rows, columns=["track_idx", *AUDIO_FEATURES, "year"])

        # keep genre labels out of the model but available for sanity checks
        audio["genre"] = [GENRES[track_genre[i]] for i in keep]

    ds = Dataset(
        X=X, tracks=tracks, playlists=pd.DataFrame(pl_meta), audio=audio,
        meta={"source": "synthetic", "seed": cfg.seed, "n_genres": len(GENRES),
              "warning": "SYNTHETIC — engineering evidence only, never CV numbers"},
    )
    LOG.info("synthetic dataset ready\n%s", ds.describe())
    return ds
