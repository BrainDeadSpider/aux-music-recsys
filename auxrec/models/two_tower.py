"""Two-Tower Neural Retrieval Model with Optional Audio Conditioning (PyTorch).

Architecture & why it complements ALS / Item-Item CF:
-----------------------------------------------------
1. **Native strong generalisation (zero fold-in solve):** Unlike matrix
   factorisation (which must solve a per-playlist ridge system at inference),
   the Playlist (Query) Tower encodes any unseen playlist's seed tracks directly
   via a forward pass in O(|seed|) time.
2. **Audio conditioning:** When `use_audio=True` and `ds.audio` is available,
   both towers concatenate standardized audio-feature vectors (track audio for
   the Item Tower; mean + std audio profile of the seed tracks for the Playlist
   Tower), letting retrieval incorporate acoustic/era compatibility alongside
   co-listening structure and giving cold/rare tracks a content representation.
3. **Training objective (Sampled InfoNCE with log-Q popularity correction):**
   For each training playlist we randomly split interactions into a seed subset
   and a target track (mirroring the leave-last-N continuation task), compute
   L2-normalized tower embeddings u_p, v_i, and optimize temperature-scaled
   in-batch cross-entropy with Yi et al. (YouTube DNN, 2019) log-Q correction
   so frequent head tracks are not unfairly over-penalized as in-batch negatives.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Optional

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.schema import AUDIO_FEATURES, Dataset
from ..utils import LOG
from .base import Recommender


@dataclass
class TwoTowerConfig:
    dim: int = 64
    epochs: int = 10
    batch_size: int = 1024
    samples_per_epoch: int = 360_000
    lr: float = 3e-3
    weight_decay: float = 1e-5
    temperature: float = 0.07
    use_audio: bool = True
    logq_correction: bool = True
    max_seed_len: int = 48
    seed: int = 42


class _DualEncoder(nn.Module):
    def __init__(self, n_items: int, n_artists: int, dim: int, audio_dim: int = 0) -> None:
        super().__init__()
        self.audio_dim = audio_dim
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=n_items)
        self.artist_emb = nn.Embedding(n_artists + 1, dim // 2, padding_idx=n_artists)
        nn.init.normal_(self.item_emb.weight, std=0.05)
        nn.init.normal_(self.artist_emb.weight, std=0.05)
        with torch.no_grad():
            self.item_emb.weight[n_items].zero_()
            self.artist_emb.weight[n_artists].zero_()

        item_in = dim + (dim // 2) + audio_dim
        self.item_mlp = nn.Sequential(
            nn.Linear(item_in, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        # Playlist tower pools seed item vectors + optional mean/std audio profile
        query_in = dim + (dim // 2) + (2 * audio_dim if audio_dim > 0 else 0)
        self.query_mlp = nn.Sequential(
            nn.Linear(query_in, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def encode_items(
        self,
        item_ids: torch.Tensor,
        artist_ids: torch.Tensor,
        audio_vecs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        parts = [self.item_emb(item_ids), self.artist_emb(artist_ids)]
        if self.audio_dim > 0 and audio_vecs is not None:
            parts.append(audio_vecs)
        h = self.item_mlp(torch.cat(parts, dim=-1))
        return F.normalize(h, p=2, dim=-1)

    def encode_queries(
        self,
        seed_ids: torch.Tensor,
        seed_artists: torch.Tensor,
        seed_mask: torch.Tensor,
        seed_audio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Masked mean pooling over seed tracks
        w = seed_mask.unsqueeze(-1).float()                    # (B, L, 1)
        denom = w.sum(dim=1).clamp_min(1.0)                    # (B, 1)
        e_item = (self.item_emb(seed_ids) * w).sum(dim=1) / denom
        e_art = (self.artist_emb(seed_artists) * w).sum(dim=1) / denom
        parts = [e_item, e_art]
        if self.audio_dim > 0 and seed_audio is not None:
            a_mean = (seed_audio * w).sum(dim=1) / denom
            diff = (seed_audio - a_mean.unsqueeze(1)) * w
            a_std = torch.sqrt((diff * diff).sum(dim=1) / denom + 1e-6)
            parts.extend([a_mean, a_std])
        h = self.query_mlp(torch.cat(parts, dim=-1))
        return F.normalize(h, p=2, dim=-1)


class TwoTowerRecommender(Recommender):
    """PyTorch Two-Tower retriever with optional audio conditioning."""

    def __init__(self, cfg: TwoTowerConfig | None = None, name: str | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TwoTowerConfig()
        self.name = name or ("two-tower + audio" if self.cfg.use_audio else "two-tower (ID+artist)")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_: Optional[_DualEncoder] = None
        self.item_matrix_: Optional[np.ndarray] = None
        self.artist_codes_: Optional[np.ndarray] = None
        self.audio_mat_: Optional[np.ndarray] = None
        self.train_losses_: list[float] = []

    def _prepare_audio(self, ds: Dataset) -> Optional[np.ndarray]:
        if not self.cfg.use_audio or ds.audio is None:
            return None
        cols = [c for c in AUDIO_FEATURES + ["year"] if c in ds.audio.columns]
        if not cols:
            return None
        a = ds.audio.sort_values("track_idx")[cols].to_numpy(dtype=np.float32)
        mean = np.nanmean(a, axis=0, keepdims=True)
        std = np.nanstd(a, axis=0, keepdims=True) + 1e-6
        a = np.nan_to_num((a - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(a, -4.0, 4.0).astype(np.float32)

    def _fit(self, X: sp.csr_matrix, ds: Dataset) -> None:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)

        n_playlists, n_items = X.shape
        artist_codes = ds.tracks["artist_name"].astype("category").cat.codes.to_numpy(dtype=np.int64)
        n_artists = int(artist_codes.max()) + 1
        self.artist_codes_ = artist_codes

        audio_mat = self._prepare_audio(ds)
        self.audio_mat_ = audio_mat
        audio_dim = audio_mat.shape[1] if audio_mat is not None else 0

        # Pre-extract per-playlist track lists (filter to playlists with >= 2 tracks)
        indptr, indices = X.indptr, X.indices
        lens = np.diff(indptr)
        valid_pls = np.where(lens >= 2)[0]
        pl_tracks = [indices[indptr[p]:indptr[p + 1]] for p in valid_pls]
        n_valid = len(pl_tracks)

        # Item sampling probabilities for Yi et al. log-Q bias correction
        pop = np.asarray(X.sum(axis=0)).ravel().astype(np.float64)
        q_prob = (pop + 1.0) / (pop.sum() + n_items)
        log_q_t = torch.tensor(np.log(q_prob), dtype=torch.float32, device=self.device)

        artist_t = torch.tensor(
            np.append(artist_codes, n_artists), dtype=torch.long, device=self.device
        )
        audio_t = None
        if audio_mat is not None:
            pad_row = np.zeros((1, audio_dim), dtype=np.float32)
            audio_t = torch.tensor(
                np.vstack([audio_mat, pad_row]), dtype=torch.float32, device=self.device
            )

        model = _DualEncoder(n_items, n_artists, cfg.dim, audio_dim=audio_dim).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        # Adaptive sample budget for tiny synthetic smoke tests vs full 92k MPD
        steps_per_epoch = max(1, min(cfg.samples_per_epoch, max(n_valid * 4, cfg.batch_size * 4)) // cfg.batch_size)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs * steps_per_epoch))

        LOG.info("training %s on %s (dim=%d, audio_dim=%d, epochs=%d, steps/ep=%d, batch=%d)",
                 self.name, self.device, cfg.dim, audio_dim, cfg.epochs, steps_per_epoch, cfg.batch_size)

        L = cfg.max_seed_len
        self.train_losses_ = []
        model.train()
        for ep in range(cfg.epochs):
            ep_loss = 0.0
            t_ep = time.perf_counter()
            for _ in range(steps_per_epoch):
                chosen = rng.integers(0, n_valid, size=cfg.batch_size)
                seed_arr = np.full((cfg.batch_size, L), n_items, dtype=np.int64)
                mask_arr = np.zeros((cfg.batch_size, L), dtype=np.bool_)
                pos_arr = np.empty(cfg.batch_size, dtype=np.int64)

                for b_i, pi in enumerate(chosen):
                    trks = pl_tracks[pi]
                    m = trks.size
                    pos_idx = int(rng.integers(0, m))
                    pos_arr[b_i] = trks[pos_idx]
                    # Sample up to L seed tracks excluding the chosen target
                    if m - 1 <= L:
                        s = np.concatenate([trks[:pos_idx], trks[pos_idx + 1:]])
                    else:
                        # Fast random subset without replacement
                        pick = rng.choice(m - 1, size=L, replace=False)
                        pick = np.where(pick >= pos_idx, pick + 1, pick)
                        s = trks[pick]
                    seed_arr[b_i, : s.size] = s
                    mask_arr[b_i, : s.size] = True

                s_ids = torch.from_numpy(seed_arr).to(self.device, non_blocking=True)
                s_mask = torch.from_numpy(mask_arr).to(self.device, non_blocking=True)
                p_ids = torch.from_numpy(pos_arr).to(self.device, non_blocking=True)

                s_art = artist_t[s_ids]
                p_art = artist_t[p_ids]
                s_aud = audio_t[s_ids] if audio_t is not None else None
                p_aud = audio_t[p_ids] if audio_t is not None else None

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    u = model.encode_queries(s_ids, s_art, s_mask, s_aud)
                    v = model.encode_items(p_ids, p_art, p_aud)
                    logits = (u @ v.T) / cfg.temperature
                    if cfg.logq_correction:
                        logits = logits - log_q_t[p_ids].unsqueeze(0)
                    labels = torch.arange(cfg.batch_size, device=self.device)
                    loss = F.cross_entropy(logits, labels)

                prev_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if not use_amp or scaler.get_scale() >= prev_scale:
                    scheduler.step()
                ep_loss += float(loss.item())

            avg_loss = ep_loss / steps_per_epoch
            self.train_losses_.append(round(avg_loss, 4))
            LOG.info("  epoch %d/%d  loss=%.4f  (%.1fs)", ep + 1, cfg.epochs, avg_loss, time.perf_counter() - t_ep)

        # Precompute normalized item tower matrix V: (n_items, dim) for fast inference
        model.eval()
        self.model_ = model
        all_vecs = []
        with torch.no_grad():
            for start in range(0, n_items, 8192):
                end = min(n_items, start + 8192)
                ids = torch.arange(start, end, dtype=torch.long, device=self.device)
                art = artist_t[ids]
                aud = audio_t[ids] if audio_t is not None else None
                all_vecs.append(model.encode_items(ids, art, aud).cpu().numpy())
        self.item_matrix_ = np.vstack(all_vecs).astype(np.float32)

    def _score(self, seeds: sp.csr_matrix) -> np.ndarray:
        assert self.model_ is not None and self.item_matrix_ is not None
        assert self.artist_codes_ is not None
        n_q = seeds.shape[0]
        n_items = self.n_items
        n_artists = int(self.artist_codes_.max()) + 1

        max_len = max(1, min(int(np.diff(seeds.indptr).max(initial=1)), 128))
        seed_arr = np.full((n_q, max_len), n_items, dtype=np.int64)
        mask_arr = np.zeros((n_q, max_len), dtype=np.bool_)
        for i in range(n_q):
            cols = seeds.indices[seeds.indptr[i]:seeds.indptr[i + 1]]
            if cols.size:
                take = cols[:max_len]
                seed_arr[i, : take.size] = take
                mask_arr[i, : take.size] = True

        artist_ext = np.append(self.artist_codes_, n_artists)
        s_ids = torch.from_numpy(seed_arr).to(self.device)
        s_mask = torch.from_numpy(mask_arr).to(self.device)
        s_art = torch.from_numpy(artist_ext[seed_arr]).to(self.device)

        s_aud = None
        if self.audio_mat_ is not None:
            pad_row = np.zeros((1, self.audio_mat_.shape[1]), dtype=np.float32)
            aud_ext = np.vstack([self.audio_mat_, pad_row])
            s_aud = torch.from_numpy(aud_ext[seed_arr]).to(self.device)

        with torch.no_grad():
            u = self.model_.encode_queries(s_ids, s_art, s_mask, s_aud).cpu().numpy().astype(np.float32)
        return u @ self.item_matrix_.T
