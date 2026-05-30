"""
tests/unit/test_hybrid.py
--------------------------
Unit tests for app/models/hybrid.py
Uses tiny synthetic models — no real checkpoints needed.

Run:
    pytest tests/unit/test_hybrid.py -v
"""

import numpy as np
import pytest
import torch

from app.models.base import ItemScore
from app.models.hybrid import (
    FusionMLP,
    NeuralHybridModel,
    WeightedHybridModel,
)


# ── Minimal stub models ────────────────────────────────────────────────────────

N_USERS = 10
N_ITEMS = 30
N_FACTORS = 8


class _StubCF:
    """Minimal SVD stub that satisfies the interface hybrid.py calls."""

    n_users   = N_USERS
    n_items   = N_ITEMS
    n_factors = N_FACTORS

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self._pu = rng.standard_normal((N_USERS, N_FACTORS)).astype(np.float32)
        self._pi = rng.standard_normal((N_ITEMS, N_FACTORS)).astype(np.float32)

    class _TrainsetStub:
        def to_raw_iid(self, inner):  return str(inner)
        def to_inner_iid(self, raw):  return int(raw)
        def to_raw_uid(self, inner):  return str(inner)

    _trainset = _TrainsetStub()

    def score(self, user_id, item_id):
        raw = float(np.dot(self._pu[user_id % N_USERS], self._pi[item_id % N_ITEMS]))
        return float(1 / (1 + np.exp(-raw)))

    def score_all_items(self, user_id):
        raw = self._pi @ self._pu[user_id % N_USERS]
        return (1 / (1 + np.exp(-raw))).astype(np.float32)

    def get_user_vector(self, user_id):
        return self._pu[user_id % N_USERS].copy()

    def get_all_user_vectors(self):
        return self._pu.copy()

    def recommend(self, user_id, n=10, seen_items=None):
        seen   = seen_items or set()
        scores = self.score_all_items(user_id)
        results = []
        for i in np.argsort(scores)[::-1]:
            if int(i) in seen:
                continue
            results.append(ItemScore(item_id=int(i), score=float(scores[i])))
            if len(results) >= n:
                break
        return results


class _StubCB:
    """Minimal ContentBasedModel stub."""

    _is_fitted = True

    def __init__(self, seed=1, embed_dim=N_FACTORS):
        rng  = np.random.default_rng(seed)
        self.n_items = N_ITEMS
        self.embed_dim = embed_dim
        embs = rng.standard_normal((N_ITEMS, embed_dim)).astype(np.float32)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        self._embeddings = embs / (norms + 1e-8)

    def get_all_embeddings(self):
        return self._embeddings

    def get_embedding(self, item_id):
        if item_id >= N_ITEMS:
            return None
        return self._embeddings[item_id].copy()

    def score_items_for_user_vector(self, user_vec, seen_items=None, n=10):
        seen   = seen_items or set()
        uv     = user_vec / (np.linalg.norm(user_vec) + 1e-8)
        sims   = self._embeddings @ uv
        results = []
        for i in np.argsort(sims)[::-1]:
            if int(i) in seen:
                continue
            results.append(ItemScore(item_id=int(i), score=float(sims[i])))
            if len(results) >= n:
                break
        return results


@pytest.fixture(scope="module")
def cf():
    return _StubCF()


@pytest.fixture(scope="module")
def cb():
    return _StubCB()


@pytest.fixture(scope="module")
def user_activity():
    return {i: (i + 1) * 10 for i in range(N_USERS)}


@pytest.fixture(scope="module")
def item_popularity():
    return {i: (i + 1) * 5 for i in range(N_ITEMS)}


# ── WeightedHybridModel ────────────────────────────────────────────────────────

class TestWeightedHybridModel:

    def test_init_and_recommend(self, cf, cb, user_activity, item_popularity):
        model = WeightedHybridModel(alpha=0.6)
        model.init(cf, cb, user_activity, item_popularity)
        recs = model.recommend(user_id=0, n=5)
        assert len(recs) <= 5
        assert all(isinstance(r, ItemScore) for r in recs)

    def test_scores_descending(self, cf, cb, user_activity, item_popularity):
        model = WeightedHybridModel(alpha=0.5)
        model.init(cf, cb, user_activity, item_popularity)
        recs   = model.recommend(user_id=0, n=10)
        scores = [r.score for r in recs]
        assert scores == sorted(scores, reverse=True)

    def test_seen_items_excluded(self, cf, cb, user_activity, item_popularity):
        model = WeightedHybridModel(alpha=0.5)
        model.init(cf, cb, user_activity, item_popularity)
        seen = {0, 1, 2, 3, 4}
        recs = model.recommend(user_id=0, n=5, seen_items=seen)
        assert all(r.item_id not in seen for r in recs)

    def test_alpha_extremes(self, cf, cb, user_activity, item_popularity):
        # alpha=1.0 should behave like pure CF
        # alpha=0.0 should behave like pure CB
        for alpha in [0.0, 1.0]:
            model = WeightedHybridModel(alpha=alpha)
            model.init(cf, cb, user_activity, item_popularity)
            recs = model.recommend(user_id=0, n=5)
            assert len(recs) > 0

    def test_no_duplicate_items(self, cf, cb, user_activity, item_popularity):
        model = WeightedHybridModel(alpha=0.5)
        model.init(cf, cb, user_activity, item_popularity)
        recs    = model.recommend(user_id=0, n=15)
        item_ids = [r.item_id for r in recs]
        assert len(item_ids) == len(set(item_ids))

    def test_dimension_mismatch_is_handled(self, cf, user_activity, item_popularity):
        cb = _StubCB(embed_dim=5)
        model = WeightedHybridModel(alpha=0.5)
        model.init(cf, cb, user_activity, item_popularity)

        recs = model.recommend(user_id=0, n=5)
        assert len(recs) > 0
        assert all(isinstance(r, ItemScore) for r in recs)

        score = model.score(user_id=0, item_id=1)
        assert 0.0 <= score <= 1.0

    def test_save_load(self, cf, cb, user_activity, item_popularity, tmp_path):
        model = WeightedHybridModel(alpha=0.7)
        model.init(cf, cb, user_activity, item_popularity)
        path   = tmp_path / "weighted.pkl"
        model.save(path)
        loaded = WeightedHybridModel.load(path)
        assert abs(loaded.alpha - 0.7) < 1e-6
        # Re-init loaded model with stubs (save only persists alpha)
        loaded.init(cf, cb, user_activity, item_popularity)
        recs = loaded.recommend(user_id=0, n=5)
        assert len(recs) > 0


# ── FusionMLP ─────────────────────────────────────────────────────────────────

class TestFusionMLP:

    def test_output_shape(self):
        mlp = FusionMLP()
        x   = torch.randn(8, 4)
        out = mlp(x)
        assert out.shape == (8, 1)

    def test_output_in_01(self):
        mlp = FusionMLP()
        x   = torch.randn(32, 4)
        out = mlp(x)
        assert (out >= 0).all() and (out <= 1).all()

    def test_grad_flows(self):
        mlp = FusionMLP()
        x   = torch.randn(4, 4)
        out = mlp(x).sum()
        out.backward()
        for p in mlp.parameters():
            assert p.grad is not None

    def test_single_sample(self):
        mlp = FusionMLP()
        x   = torch.tensor([[0.8, 0.6, 0.5, 0.3]])
        out = mlp(x)
        assert out.shape == (1, 1)
        assert 0.0 <= out.item() <= 1.0


# ── NeuralHybridModel ─────────────────────────────────────────────────────────

class TestNeuralHybridModel:

    @pytest.fixture
    def neural_model(self, cf, cb, user_activity, item_popularity):
        model = NeuralHybridModel()
        model.init(cf, cb, user_activity, item_popularity, mlp=FusionMLP())
        return model

    def test_recommend_returns_items(self, neural_model):
        recs = neural_model.recommend(user_id=0, n=5)
        assert len(recs) > 0
        assert all(isinstance(r, ItemScore) for r in recs)

    def test_seen_items_excluded(self, neural_model):
        seen = {0, 1, 2}
        recs = neural_model.recommend(user_id=0, n=5, seen_items=seen)
        assert all(r.item_id not in seen for r in recs)

    def test_scores_in_01(self, neural_model):
        recs = neural_model.recommend(user_id=0, n=10)
        assert all(0.0 <= r.score <= 1.0 for r in recs)

    def test_no_duplicates(self, neural_model):
        recs    = neural_model.recommend(user_id=0, n=15)
        item_ids = [r.item_id for r in recs]
        assert len(item_ids) == len(set(item_ids))

    def test_bin_helper(self):
        bins = [0, 20, 50, 200]
        assert NeuralHybridModel._bin(5,   bins) == 0.0
        assert NeuralHybridModel._bin(25,  bins) > 0.0
        assert NeuralHybridModel._bin(200, bins) == 1.0

    def test_save_load(self, neural_model, cf, cb, user_activity, item_popularity, tmp_path):
        path = tmp_path / "neural.pt"
        neural_model.save(path)
        loaded = NeuralHybridModel.load(path)
        # Re-init with stubs
        loaded.init(cf, cb, user_activity, item_popularity, mlp=loaded._mlp)
        recs = loaded.recommend(user_id=0, n=5)
        assert len(recs) > 0

    def test_score_single_item(self, neural_model):
        s = neural_model.score(user_id=0, item_id=5)
        assert 0.0 <= s <= 1.0