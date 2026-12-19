"""Metrics are checked against values computed by hand, not against themselves.

A metrics test that calls the same function twice proves nothing. Each case here
has an arithmetic expectation written out in the comment.
"""
import numpy as np
import pytest

from auxrec.evaluation.metrics import (bootstrap_ci, hit_rate_at_k, mrr,
                                       ndcg_at_k, paired_bootstrap_lift,
                                       r_precision, recall_at_k)


def test_recall_denominator_is_full_ground_truth():
    ranked = np.array([1, 2, 3, 4, 5])
    target = np.array([3, 9, 10, 11])          # 1 of 4 found in top 5
    assert recall_at_k(ranked, target, 5) == pytest.approx(0.25)
    # and NOT 1/min(5,4) = 0.25 by coincidence -> use a case where they differ
    target2 = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])   # 3 of 10 in top 3
    assert recall_at_k(ranked, target2, 3) == pytest.approx(0.3)


def test_ndcg_perfect_ranking_is_one():
    ranked = np.array([7, 8, 9, 1, 2])
    target = np.array([7, 8, 9])
    assert ndcg_at_k(ranked, target, 5) == pytest.approx(1.0)


def test_ndcg_hand_computed():
    # hits at positions 1 and 3 (1-indexed)
    # DCG  = 1/log2(2) + 1/log2(4) = 1.0 + 0.5 = 1.5
    # IDCG = 1/log2(2) + 1/log2(3) = 1.0 + 0.6309297 = 1.6309297
    ranked = np.array([10, 99, 20, 98, 97])
    target = np.array([10, 20])
    assert ndcg_at_k(ranked, target, 5) == pytest.approx(1.5 / 1.6309297535714575, rel=1e-9)


def test_ndcg_idcg_capped_at_k():
    # 4 relevant items but K=2: ideal DCG uses only 2 slots
    ranked = np.array([1, 2, 50, 51])
    target = np.array([1, 2, 3, 4])
    assert ndcg_at_k(ranked, target, 2) == pytest.approx(1.0)


def test_r_precision_uses_len_target_as_cutoff():
    ranked = np.array([1, 2, 3, 4, 5, 6])
    target = np.array([3, 6, 99])              # R=3; only 3 is inside top-3
    assert r_precision(ranked, target) == pytest.approx(1 / 3)


def test_hit_rate_and_mrr():
    ranked = np.array([5, 6, 7])
    assert hit_rate_at_k(ranked, np.array([7]), 3) == 1.0
    assert hit_rate_at_k(ranked, np.array([8]), 3) == 0.0
    assert mrr(ranked, np.array([6]), 3) == pytest.approx(0.5)


def test_empty_target_never_divides_by_zero():
    ranked = np.array([1, 2, 3])
    empty = np.array([], dtype=int)
    assert recall_at_k(ranked, empty, 3) == 0.0
    assert ndcg_at_k(ranked, empty, 3) == 0.0
    assert r_precision(ranked, empty) == 0.0


def test_bootstrap_ci_brackets_the_mean():
    x = np.random.default_rng(0).normal(0.4, 0.1, 500)
    lo, hi = bootstrap_ci(x, n_boot=500, seed=1)
    assert lo < x.mean() < hi
    assert hi - lo < 0.05                       # 500 samples -> tight interval


def test_paired_bootstrap_detects_no_difference():
    rng = np.random.default_rng(3)
    a = rng.normal(0.3, 0.2, 400)
    b = a + rng.normal(0, 0.001, 400)           # identical up to noise
    res = paired_bootstrap_lift(a, b, n_boot=500, seed=2)
    assert not res["significant"], "a null difference must not be called significant"
    assert res["ci_low"] < 0 < res["ci_high"]


def test_paired_bootstrap_detects_real_difference():
    rng = np.random.default_rng(4)
    b = rng.normal(0.30, 0.10, 400)
    a = b + 0.05
    res = paired_bootstrap_lift(a, b, n_boot=500, seed=2)
    assert res["significant"]
    assert res["abs_diff"] == pytest.approx(0.05, abs=1e-6)


def test_paired_bootstrap_rejects_mismatched_shapes():
    with pytest.raises(AssertionError):
        paired_bootstrap_lift(np.zeros(5), np.zeros(6))
