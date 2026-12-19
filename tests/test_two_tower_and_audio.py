"""Unit tests for AUX Two-Tower neural retrieval & audio conditioning."""
from __future__ import annotations

import torch

from auxrec.config import Config
from auxrec.data.build import build_dataset
from auxrec.evaluation.split import make_split
from auxrec.models.two_tower import TwoTowerConfig, TwoTowerRecommender


def test_two_tower_fit_recommend_and_seed_exclusion(tmp_path):
    cfg = Config()
    cfg.data.source = "synthetic"
    cfg.data.synth_playlists = 300
    cfg.data.synth_tracks = 250
    cfg.data.synth_artists = 60
    cfg.data.min_track_count = 3
    cfg.data.processed_dir = str(tmp_path / "proc")
    cfg.split.n_test_playlists = 30
    cfg.split.n_val_playlists = 15
    ds = build_dataset(cfg, force=True)
    split = make_split(ds, cfg)
    seeds = split.seeds_matrix("test")

    for use_audio in (False, True):
        model = TwoTowerRecommender(
            TwoTowerConfig(dim=16, epochs=2, batch_size=32, samples_per_epoch=256,
                           use_audio=use_audio, seed=7)
        )
        # Keep unit test lightweight on CPU so it runs cleanly in CI without GPU contention
        model.device = torch.device("cpu")
        model.fit(split.X_train, ds)
        assert model.item_matrix_ is not None
        assert model.item_matrix_.shape == (ds.n_tracks, 16)
        assert len(model.train_losses_) == 2
        if use_audio:
            assert model.audio_mat_ is not None

        recs = model.recommend(seeds, k=10, exclude_seen=True)
        assert len(recs) == len(split.test)
        for ho, r in zip(split.test, recs):
            assert len(r) == 10
            assert set(r.tolist()).isdisjoint(set(ho.seed.tolist()))
