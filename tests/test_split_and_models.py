"""Leakage tests and the model ladder.

The leakage tests are the important ones. A recsys with a leak produces
beautiful numbers and fails in the interview, so these assertions are the
difference between a result and a claim.
"""
import numpy as np
import pytest

from auxrec.config import Config
from auxrec.data.build import build_dataset
from auxrec.evaluation.harness import evaluate
from auxrec.evaluation.split import make_split
from auxrec.models.als import ALSRecommender, fit_als_numpy
from auxrec.models.base import RandomRecommender, top_k
from auxrec.models.item_item import ItemItemCF
from auxrec.models.popularity import PopularityRecommender


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    cfg = Config()
    cfg.data.source = "synthetic"
    cfg.data.synth_playlists = 1500
    cfg.data.synth_tracks = 1200
    cfg.data.synth_artists = 200
    cfg.data.min_track_count = 3
    cfg.data.processed_dir = str(tmp_path_factory.mktemp("proc"))
    cfg.split.n_test_playlists = 150
    cfg.split.n_val_playlists = 60
    cfg.als.factors = 24
    cfg.als.iterations = 6
    ds = build_dataset(cfg, force=True)
    split = make_split(ds, cfg)
    return cfg, ds, split


# --------------------------------------------------------------------------- #
# leakage
# --------------------------------------------------------------------------- #
def test_held_out_playlists_are_absent_from_training_matrix(tiny):
    _, ds, split = tiny
    held = {h.row for h in split.test} | {h.row for h in split.val}
    assert not (set(split.train_rows.tolist()) & held)
    assert split.X_train.shape[0] == len(split.train_rows)


def test_seed_and_target_are_always_disjoint(tiny):
    _, _, split = tiny
    for h in split.test:
        assert np.intersect1d(h.seed, h.target).size == 0
        assert h.seed.size >= 3 and h.target.size >= 1


def test_target_is_the_tail_of_the_playlist_in_position_order(tiny):
    _, ds, split = tiny
    for h in split.test[:20]:
        order = np.asarray(ds.playlists.iloc[h.row]["track_order"])
        assert np.array_equal(np.concatenate([h.seed, h.target]), order[:h.seed.size + h.target.size])


def test_track_index_space_stays_global(tiny):
    _, ds, split = tiny
    assert split.X_train.shape[1] == ds.n_tracks == split.n_tracks


def test_reachable_ceiling_is_a_probability(tiny):
    _, _, split = tiny
    c = split.stats["reachable_ceiling"]
    assert 0.0 <= c <= 1.0


def test_split_is_deterministic(tiny):
    cfg, ds, split = tiny
    again = make_split(ds, cfg)
    assert [h.row for h in again.test] == [h.row for h in split.test]


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
def test_recommendations_never_include_seed_tracks(tiny):
    _, ds, split = tiny
    m = PopularityRecommender().fit(split.X_train, ds)
    seeds = split.seeds_matrix("test")[:40]
    recs = m.recommend(seeds, k=30)
    for i, r in enumerate(recs):
        seen = seeds.indices[seeds.indptr[i]:seeds.indptr[i + 1]]
        assert not np.intersect1d(r, seen).size, "a seed track was recommended back"


def test_recommend_returns_exactly_k_unique_items(tiny):
    _, ds, split = tiny
    m = PopularityRecommender().fit(split.X_train, ds)
    recs = m.recommend(split.seeds_matrix("test")[:10], k=25)
    for r in recs:
        assert r.size == 25 and np.unique(r).size == 25


def test_top_k_orders_descending():
    scores = np.array([[0.1, 0.9, 0.5, 0.7]])
    assert top_k(scores, 3)[0].tolist() == [1, 3, 2]


def test_ladder_random_lt_popularity_lt_collaborative(tiny):
    _, ds, split = tiny
    ks = (10, 50)
    rnd = evaluate(RandomRecommender(seed=0).fit(split.X_train, ds), split, ds, ks)
    pop = evaluate(PopularityRecommender().fit(split.X_train, ds), split, ds, ks)
    cf = evaluate(ItemItemCF().fit(split.X_train, ds), split, ds, ks)
    r = "recall@50"
    assert rnd.aggregate[r] < pop.aggregate[r], "popularity must beat random"
    assert pop.aggregate[r] < cf.aggregate[r], "CF must beat popularity on structured data"


def test_als_beats_popularity_and_fold_in_has_right_shape(tiny):
    cfg, ds, split = tiny
    als = ALSRecommender(cfg.als, seed=0).fit(split.X_train, ds)
    seeds = split.seeds_matrix("test")[:32]
    U = als.fold_in(seeds)
    assert U.shape == (32, cfg.als.factors)
    assert np.isfinite(U).all()
    pop = evaluate(PopularityRecommender().fit(split.X_train, ds), split, ds, (10, 50))
    a = evaluate(als, split, ds, (10, 50))
    assert a.aggregate["recall@50"] > pop.aggregate["recall@50"]


def test_fold_in_of_an_empty_seed_is_the_zero_vector(tiny):
    cfg, ds, split = tiny
    import scipy.sparse as sp
    als = ALSRecommender(cfg.als, seed=0).fit(split.X_train, ds)
    empty = sp.csr_matrix((1, ds.n_tracks), dtype=np.float32)
    assert np.allclose(als.fold_in(empty), 0.0)


def test_numpy_als_reference_agrees_with_library_direction(tiny):
    """The hand-written solver and the library should rank items similarly.

    Not identical — different init, different iteration order — but a low
    correlation would mean one of them is wrong.
    """
    cfg, ds, split = tiny
    lib = ALSRecommender(cfg.als, seed=0).fit(split.X_train, ds)
    ref = fit_als_numpy(split.X_train, factors=24, reg=cfg.als.regularization,
                        alpha=cfg.als.alpha, iterations=8, seed=0)
    seeds = split.seeds_matrix("test")[:16]
    a = lib._score(seeds).ravel()
    manual = ALSRecommender(cfg.als, seed=0)
    manual.item_factors_ = ref
    manual.VtV_ = ref.T @ ref
    manual.n_items = ds.n_tracks
    b = manual._score(seeds).ravel()
    rho = np.corrcoef(np.argsort(np.argsort(-a)), np.argsort(np.argsort(-b)))[0, 1]
    assert rho > 0.3, f"reference and library ALS disagree badly (rank corr {rho:.2f})"


def test_item_item_similarity_has_zero_diagonal(tiny):
    _, ds, split = tiny
    cf = ItemItemCF().fit(split.X_train, ds)
    S = cf.S_.tocsr()
    diag = np.array([S[i, i] for i in range(0, S.shape[0], 97)])
    assert np.allclose(diag, 0.0), "an item must not be its own neighbour"
