"""
tests/unit/test_metrics.py
--------------------------
Unit tests for app/utils/metrics.py.
No data files needed — all synthetic.

Run:
    pytest tests/unit/test_metrics.py -v
"""

import numpy as np
import pytest

from app.utils.metrics import (
    catalog_coverage,
    evaluate_at_k,
    intra_list_diversity,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


class TestNDCGAtK:
    def test_perfect_recommendation(self):
        recs     = [1, 2, 3, 4, 5]
        relevant = {1, 2, 3, 4, 5}
        score = ndcg_at_k(recs, relevant, k=5)
        assert abs(score - 1.0) < 1e-9

    def test_no_hits(self):
        recs     = [10, 11, 12]
        relevant = {1, 2, 3}
        assert ndcg_at_k(recs, relevant, k=3) == 0.0

    def test_empty_relevant(self):
        assert ndcg_at_k([1, 2, 3], set(), k=3) == 0.0

    def test_partial_hits(self):
        # First item is relevant, second is not — should be between 0 and 1
        recs     = [1, 99, 2]
        relevant = {1, 2}
        score = ndcg_at_k(recs, relevant, k=3)
        assert 0.0 < score < 1.0

    def test_higher_rank_hit_beats_lower(self):
        relevant = {1, 2}
        recs_good = [1, 2, 99, 99, 99]  # hits at rank 1, 2
        recs_bad  = [99, 99, 99, 1, 2]  # hits at rank 4, 5
        assert ndcg_at_k(recs_good, relevant, k=5) > ndcg_at_k(recs_bad, relevant, k=5)

    def test_cutoff_respected(self):
        # Relevant item at position 4 should not count when k=3
        recs     = [99, 99, 99, 1]
        relevant = {1}
        assert ndcg_at_k(recs, relevant, k=3) == 0.0
        assert ndcg_at_k(recs, relevant, k=4) > 0.0


class TestPrecisionAtK:
    def test_all_relevant(self):
        assert precision_at_k([1, 2, 3], {1, 2, 3}, k=3) == 1.0

    def test_none_relevant(self):
        assert precision_at_k([1, 2, 3], {4, 5, 6}, k=3) == 0.0

    def test_half_relevant(self):
        assert precision_at_k([1, 2, 3, 4], {1, 3}, k=4) == 0.5

    def test_cutoff(self):
        # Only first 2 evaluated when k=2
        assert precision_at_k([1, 99, 99], {1}, k=2) == 0.5


class TestRecallAtK:
    def test_all_found(self):
        assert recall_at_k([1, 2, 3], {1, 2, 3}, k=3) == 1.0

    def test_none_found(self):
        assert recall_at_k([1, 2, 3], {4, 5}, k=3) == 0.0

    def test_partial(self):
        assert recall_at_k([1, 2, 99, 99], {1, 2, 3, 4}, k=4) == 0.5

    def test_empty_relevant(self):
        assert recall_at_k([1, 2], set(), k=2) == 0.0


class TestCatalogCoverage:
    def test_full_coverage(self):
        all_recs = [[0, 1], [2, 3], [4, 5]]
        assert catalog_coverage(all_recs, n_items=6) == 1.0

    def test_no_coverage(self):
        assert catalog_coverage([], n_items=10) == 0.0

    def test_partial_coverage(self):
        all_recs = [[0, 1], [0, 1]]  # only 2 unique out of 10
        assert catalog_coverage(all_recs, n_items=10) == 0.2

    def test_zero_n_items(self):
        assert catalog_coverage([[1, 2]], n_items=0) == 0.0


class TestIntraListDiversity:
    def _make_features(self, n, d=4, seed=42):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((n, d)).astype(np.float32)

    def test_identical_items_have_zero_diversity(self):
        feats = np.ones((5, 4), dtype=np.float32)
        div = intra_list_diversity([0, 0, 0], feats, k=3)
        assert abs(div) < 1e-5

    def test_orthogonal_items_have_max_diversity(self):
        feats = np.eye(4, dtype=np.float32)
        div = intra_list_diversity([0, 1, 2, 3], feats, k=4)
        assert div > 0.9  # cosine distance between orthogonal vectors = 1.0

    def test_single_item_returns_zero(self):
        feats = self._make_features(5)
        assert intra_list_diversity([0], feats, k=1) == 0.0

    def test_returns_value_in_range(self):
        feats = self._make_features(20)
        div = intra_list_diversity(list(range(10)), feats, k=10)
        assert 0.0 <= div <= 1.0


class TestEvaluateAtK:
    def test_perfect_model(self):
        recs = {0: [1, 2, 3], 1: [4, 5, 6]}
        gt   = {0: {1, 2, 3}, 1: {4, 5, 6}}
        res  = evaluate_at_k(recs, gt, k=3)
        assert abs(res["ndcg@3"] - 1.0) < 1e-6
        assert abs(res["precision@3"] - 1.0) < 1e-6
        assert abs(res["recall@3"] - 1.0) < 1e-6

    def test_with_coverage(self):
        recs = {0: [0, 1], 1: [2, 3]}
        gt   = {0: {0}, 1: {2}}
        res  = evaluate_at_k(recs, gt, k=2, n_items=8)
        assert "coverage@2" in res
        assert res["coverage@2"] == 0.5   # 4 unique items out of 8

    def test_skips_users_with_no_ground_truth(self):
        recs = {0: [1, 2, 3], 1: [4, 5, 6]}
        gt   = {0: {1, 2, 3}}  # user 1 has no ground truth
        res  = evaluate_at_k(recs, gt, k=3)
        assert abs(res["ndcg@3"] - 1.0) < 1e-6  # only user 0 scored