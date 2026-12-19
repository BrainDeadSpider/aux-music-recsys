"""The end-to-end conversational recommender.

    natural language
        → intent parsing (LLM, typed output)
        → candidate generation  (BM25 ∪ ALS ∪ item-item ∪ popularity floor)
        → hard filters          (era, tempo, instrumental, exclusions)
        → blended re-ranking    (z-scored fusion + mood proximity)
        → diversification       (artist cap)
        → sequencing            (energy curve)

Three design points worth stating out loud:

**The LLM ranks nothing.**  It converts language into filters and stops.  All
ordering is done by retrieval and the blend, which are measurable offline.  A
design where the LLM picks the tracks is untestable, slower, more expensive and
hallucinates songs that do not exist — the last one being fatal, since a
recommender must only ever return catalogue IDs it actually has.

**Sequencing is a reordering, not a re-selection.**  "Builds energy" changes the
*order* of the chosen k, never which k were chosen, so it cannot damage
relevance — Recall@k and NDCG@k on a set-based ground truth are unchanged by it.
That separation is what makes the feature safe to ship without re-running the
offline evaluation.

**Every stage degrades.**  No LLM key → lexical + collaborative only. No audio
features → mood filters become no-ops with a warning. No seed tracks → the text
query is bridged into latent space via its top BM25 hits.  A pipeline whose
middle stage can take the whole thing down is not a pipeline, it is a chain.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import scipy.sparse as sp

from .config import Config, load_config
from .data.build import build_dataset
from .data.schema import Dataset, build_csr
from .llm.client import LLMClient
from .llm.intent import IntentResult, parse_intent
from .llm.schema import IntentFilters
from .models.als import ALSRecommender
from .models.item_item import ItemItemCF
from .models.popularity import PopularityRecommender
from .retrieval.bm25 import BM25Index, build_bm25
from .retrieval.text import build_track_documents, tokenize
from .utils import LOG, ensure_dir, timed


@dataclass
class TrackRec:
    track_idx: int
    name: str
    artist: str
    score: float
    year: Optional[int] = None
    energy: Optional[float] = None
    sources: list[str] = field(default_factory=list)

    def line(self, i: int) -> str:
        bits = f"{i + 1:>3}. {self.name} — {self.artist}"
        tags = []
        if self.year:
            tags.append(str(self.year))
        if self.energy is not None:
            tags.append(f"e={self.energy:.2f}")
        if self.sources:
            tags.append("+".join(self.sources))
        return bits + (f"   [{' · '.join(tags)}]" if tags else "")


@dataclass
class RecommendResult:
    query: str
    filters: IntentFilters
    tracks: list[TrackRec]
    latency_ms: dict[str, float]
    cost_usd: float
    notes: list[str] = field(default_factory=list)
    intent: Optional[IntentResult] = None

    def as_text(self) -> str:
        head = [f'"{self.query}"',
                f"  parsed → {self._filter_line()}"]
        body = [t.line(i) for i, t in enumerate(self.tracks)]
        foot = [f"  {self.latency_ms.get('total', 0):.0f} ms total "
                f"(llm {self.latency_ms.get('llm', 0):.0f} ms, "
                f"retrieval {self.latency_ms.get('retrieval', 0):.0f} ms) · "
                f"${self.cost_usd:.5f}/query"]
        if self.notes:
            foot += [f"  note: {n}" for n in self.notes]
        return "\n".join(head + [""] + body + [""] + foot)

    def _filter_line(self) -> str:
        f = self.filters
        bits = []
        if f.genres_or_moods:
            bits.append("terms=" + ",".join(f.genres_or_moods[:5]))
        if f.era_start:
            bits.append(f"era={f.era_start}-{f.era_end or f.era_start}")
        if f.target_energy is not None:
            bits.append(f"energy≈{f.target_energy:.2f}")
        if f.target_valence is not None:
            bits.append(f"valence≈{f.target_valence:.2f}")
        if f.energy_curve != "flat":
            bits.append(f"curve={f.energy_curve}")
        if f.instrumental_only:
            bits.append("instrumental")
        if f.exclude_artists:
            bits.append("exclude=" + ",".join(f.exclude_artists[:3]))
        return " · ".join(bits) or "(no constraints extracted)"


class ConversationalRecommender:
    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or load_config()
        self.ds: Dataset | None = None
        self.als: ALSRecommender | None = None
        self.cf: ItemItemCF | None = None
        self.pop: PopularityRecommender | None = None
        self.bm25: BM25Index | None = None
        self.client: LLMClient | None = None
        self._audio: dict[str, np.ndarray] = {}
        self._artist_codes: np.ndarray | None = None

    # ---- setup -----------------------------------------------------------
    def build(self, train_rows: np.ndarray | None = None,
              fit_heavy: bool = True) -> "ConversationalRecommender":
        self.ds = build_dataset(self.cfg)
        ds = self.ds
        rows = train_rows if train_rows is not None else np.arange(ds.n_playlists)
        X = ds.X[rows].tocsr()

        with timed("BM25 index over track documents"):
            docs = build_track_documents(ds, rows)
            self.bm25 = build_bm25(docs, min_df=1)

        self.pop = PopularityRecommender().fit(X, ds)
        if fit_heavy:
            self.cf = ItemItemCF(self.cfg.item_item).fit(X, ds)
            self.als = ALSRecommender(self.cfg.als, seed=self.cfg.seed).fit(X, ds)

        if ds.audio is not None:
            a = ds.audio.sort_values("track_idx")
            for col in ("energy", "valence", "danceability", "tempo",
                        "instrumentalness", "year"):
                if col in a.columns:
                    self._audio[col] = a[col].to_numpy(dtype=np.float64)
        else:
            LOG.warning("no audio features — mood/era/tempo filters will be no-ops")
        self._artist_codes = ds.tracks.artist_name.astype("category").cat.codes.to_numpy()
        self.client = LLMClient(self.cfg.llm)
        return self

    # ---- the pipeline ----------------------------------------------------
    def recommend(self, query: str, seed_tracks: Sequence[int] | None = None,
                  k: int | None = None, corpus_hint: str = "") -> RecommendResult:
        assert self.ds is not None and self.bm25 is not None, "call build() first"
        ds, notes = self.ds, []
        t_start = time.perf_counter()

        # 1 ── intent -----------------------------------------------------
        t0 = time.perf_counter()
        intent = parse_intent(self.client, query, corpus_hint=corpus_hint)
        f = intent.filters
        llm_ms = 1000 * (time.perf_counter() - t0)
        if intent.parse_failed:
            notes.append("intent parse failed — degraded to lexical retrieval on the raw query")
        if intent.canary_leaked:
            notes.append("SECURITY: canary token leaked; treat this response as compromised")
        if f.violations:
            notes.append("validator: " + "; ".join(f.violations))
        k = int(k or f.n_tracks)

        t0 = time.perf_counter()
        # 2 ── resolve any named artists / tracks into seeds ---------------
        seeds = list(seed_tracks or [])
        seeds += self._resolve_names(f.seed_artists, "artist_name")
        seeds += self._resolve_names(f.seed_tracks, "track_name")
        seeds = list(dict.fromkeys(seeds))[:200]

        # 3 ── candidate generation ---------------------------------------
        pool_n = int(self.cfg.hybrid.candidate_pool)
        sources: dict[int, set[str]] = {}
        comp: dict[str, np.ndarray] = {}

        text_q = f.text_query() or query
        bm_scores = self.bm25.score(text_q)
        bm_top = np.argsort(-bm_scores)[:pool_n]
        bm_top = bm_top[bm_scores[bm_top] > 0]
        _tag(sources, bm_top, "bm25")

        seed_vec = self._seed_vector(seeds, bm_top, bm_scores)
        als_top = np.array([], dtype=int)
        cf_top = np.array([], dtype=int)
        if self.als is not None and seed_vec.nnz:
            als_scores = self.als._score(seed_vec).ravel()
            als_top = np.argsort(-als_scores)[:pool_n]
            _tag(sources, als_top, "als")
            comp["als"] = als_scores
        if self.cf is not None and seed_vec.nnz:
            cf_scores = self.cf._score(seed_vec).ravel()
            cf_top = np.argsort(-cf_scores)[:pool_n]
            cf_top = cf_top[cf_scores[cf_top] > 0]
            _tag(sources, cf_top, "cf")
            comp["cf"] = cf_scores

        pop_scores = self.pop.scores_
        pop_top = np.argsort(-pop_scores)[:max(200, k * 6)]      # never-empty floor
        _tag(sources, pop_top, "pop")

        pool = np.unique(np.concatenate([bm_top, als_top, cf_top, pop_top]).astype(int))
        if pool.size == 0:
            pool = pop_top

        # 4 ── hard filters ------------------------------------------------
        pool, dropped = self._apply_filters(pool, f)
        if dropped:
            notes.append(dropped)
        if pool.size == 0:
            pool = pop_top
            notes.append("filters removed every candidate — relaxed to popularity floor")

        # 5 ── blended re-ranking -----------------------------------------
        score = np.zeros(pool.size, dtype=np.float64)
        w = self.cfg.hybrid
        score += w.w_bm25 * _z(bm_scores[pool])
        if "als" in comp:
            score += w.w_als * _z(comp["als"][pool])
        if "cf" in comp:
            score += w.w_item_item * _z(comp["cf"][pool])
        score += w.w_popularity * _z(np.log1p(pop_scores[pool]))
        score += self._mood_affinity(pool, f)
        if f.novelty == "deep_cuts":
            score -= 0.45 * _z(np.log1p(pop_scores[pool]))
        elif f.novelty == "familiar":
            score += 0.35 * _z(np.log1p(pop_scores[pool]))

        # never recommend a track the listener already seeded
        if seeds:
            score[np.isin(pool, seeds)] = -np.inf

        order = pool[np.argsort(-score)]
        ranked_scores = dict(zip(pool.tolist(), score.tolist()))

        # 6 ── diversify, then 7 ── sequence -------------------------------
        chosen = self._artist_capped(order, k, cap=2)
        chosen = self._sequence(chosen, f.energy_curve)
        retrieval_ms = 1000 * (time.perf_counter() - t0)

        tracks = [
            TrackRec(track_idx=int(i),
                     name=str(ds.tracks.track_name.iloc[int(i)]),
                     artist=str(ds.tracks.artist_name.iloc[int(i)]),
                     score=float(ranked_scores.get(int(i), 0.0)),
                     year=int(self._audio["year"][int(i)]) if "year" in self._audio else None,
                     energy=float(self._audio["energy"][int(i)]) if "energy" in self._audio else None,
                     sources=sorted(sources.get(int(i), set())))
            for i in chosen
        ]
        return RecommendResult(
            query=query, filters=f, tracks=tracks,
            latency_ms={"llm": llm_ms, "retrieval": retrieval_ms,
                        "total": 1000 * (time.perf_counter() - t_start)},
            cost_usd=intent.response.cost_usd, notes=notes, intent=intent)

    # ---- stages ----------------------------------------------------------
    def _resolve_names(self, names: list[str], column: str) -> list[int]:
        if not names or self.ds is None:
            return []
        col = self.ds.tracks[column].astype(str).str.lower()
        out: list[int] = []
        for nm in names:
            hit = np.flatnonzero(col.values == nm.lower())
            if hit.size == 0:
                hit = np.flatnonzero(col.str.contains(nm.lower(), regex=False).values)
            out.extend(hit[:12].tolist())
        return out

    def _seed_vector(self, seeds: list[int], bm_top: np.ndarray,
                     bm_scores: np.ndarray) -> sp.csr_matrix:
        """Seed interactions for fold-in.

        With no explicit seeds we bridge text into latent space: take the top
        BM25 hits and treat them as a pseudo-playlist.  It is a hack, it is
        stated as one, and it is what makes 'rainy evening indie' produce an ALS
        neighbourhood at all when the listener gave us no tracks to start from.
        """
        n = self.ds.n_tracks
        if seeds:
            return build_csr([0] * len(seeds), list(seeds), 1, n)
        bridge = bm_top[:25]
        if bridge.size == 0:
            return sp.csr_matrix((1, n), dtype=np.float32)
        return build_csr([0] * bridge.size, bridge.tolist(), 1, n)

    def _apply_filters(self, pool: np.ndarray, f: IntentFilters) -> tuple[np.ndarray, str]:
        if not self._audio:
            wants = f.era_start or f.tempo_min or f.tempo_max or f.instrumental_only
            return pool, ("era/tempo/instrumental filters requested but no audio "
                          "features are loaded — ignored" if wants else "")
        keep = np.ones(pool.size, dtype=bool)
        before = pool.size
        if f.era_start and "year" in self._audio:
            y = self._audio["year"][pool]
            keep &= (y >= f.era_start) & (y <= (f.era_end or 2030))
        if f.tempo_min and "tempo" in self._audio:
            keep &= self._audio["tempo"][pool] >= f.tempo_min
        if f.tempo_max and "tempo" in self._audio:
            keep &= self._audio["tempo"][pool] <= f.tempo_max
        if f.instrumental_only and "instrumentalness" in self._audio:
            keep &= self._audio["instrumentalness"][pool] >= 0.5
        if f.exclude_artists and self._artist_codes is not None:
            names = self.ds.tracks.artist_name.astype(str).str.lower().values
            bad = np.zeros(pool.size, dtype=bool)
            for a in f.exclude_artists:
                bad |= np.char.find(names[pool].astype(str), a.lower()) >= 0
            keep &= ~bad
        out = pool[keep]
        msg = (f"hard filters removed {before - out.size}/{before} candidates"
               if out.size < before else "")
        return out, msg

    def _mood_affinity(self, pool: np.ndarray, f: IntentFilters) -> np.ndarray:
        """Soft proximity to the requested mood. Absent target → zero, not 0.5."""
        s = np.zeros(pool.size)
        for field_name, key, weight in (("target_energy", "energy", 0.8),
                                        ("target_valence", "valence", 0.5),
                                        ("target_danceability", "danceability", 0.4)):
            tgt = getattr(f, field_name)
            if tgt is None or key not in self._audio:
                continue
            s -= weight * np.abs(self._audio[key][pool] - float(tgt))
        return s

    def _artist_capped(self, order: np.ndarray, k: int, cap: int = 2) -> list[int]:
        """At most ``cap`` tracks per artist.

        Without this, ALS returns eight tracks by one artist and the playlist is
        technically relevant and practically unusable — the gap between an
        offline metric and a listener.
        """
        if self._artist_codes is None:
            return order[:k].tolist()
        seen: dict[int, int] = {}
        out: list[int] = []
        for i in order:
            a = int(self._artist_codes[int(i)])
            if seen.get(a, 0) >= cap:
                continue
            seen[a] = seen.get(a, 0) + 1
            out.append(int(i))
            if len(out) >= k:
                break
        if len(out) < k:                       # relax rather than return short
            for i in order:
                if int(i) not in out:
                    out.append(int(i))
                if len(out) >= k:
                    break
        return out

    def _sequence(self, chosen: list[int], curve: str) -> list[int]:
        if curve == "flat" or "energy" not in self._audio or not chosen:
            return chosen
        e = self._audio["energy"][np.asarray(chosen)]
        order = np.argsort(e)                       # ascending energy
        if curve == "wind_down":
            order = order[::-1]
        return [chosen[i] for i in order]


# --------------------------------------------------------------------------- #
def _z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / max(x.std(), 1e-9)


def _tag(sources: dict[int, set[str]], idxs: np.ndarray, label: str) -> None:
    for i in np.asarray(idxs).tolist():
        sources.setdefault(int(i), set()).add(label)
