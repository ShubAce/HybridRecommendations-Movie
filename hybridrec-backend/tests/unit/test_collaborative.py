"""
tests/unit/test_collaborative.py
---------------------------------
Unit tests for app/models/collaborative.py.
Uses tiny synthetic data — no MovieLens files needed.

Run:
    pytest tests/unit/test_collaborative.py -v
"""

import numpy as np
import pandas as pd
import pytest

from app.models.collaborative import ALSModel, PopularityModel, SVDModel
from app.models.base import ItemScore


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_train(n_users=20, n_items=30, n_ratings=200, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    users   = rng.integers(0, n_users, size=n_ratings)
    items   = rng.integers(0, n_items, size=n_ratings)
    ratings = rng.uniform(0.5, 5.0, size=n_ratings).astype(np.float32)
    df = pd.DataFrame({"userId": users, "movieId": items,
                       "rating": ratings, "label": 1})
    return df.drop_duplicates(subset=["userId", "movieId"]).reset_index(drop=True)


@pytest.fixture(scope="module")
def train_df():
    return _make_train()


# ── PopularityModel ────────────────────────────────────────────────────────────

class TestPopularityModel:
    def test_fit_and_recommend(self, train_df):
        model = PopularityModel()
        model.fit(train_df)
        recs = model.recommend(user_id=0, n=5)
        assert len(recs) == 5
        assert all(isinstance(r, ItemScore) for r in recs)

    def test_seen_items_excluded(self, train_df):
        model = PopularityModel()
        model.fit(train_df)
        seen = {0, 1, 2, 3, 4}
        recs = model.recommend(user_id=0, n=5, seen_items=seen)
        rec_ids = {r.item_id for r in recs}
        assert rec_ids.isdisjoint(seen)

    def test_scores_descending(self, train_df):
        model = PopularityModel()
        model.fit(train_df)
        recs = model.recommend(user_id=0, n=10)
        scores = [r.score for r in recs]
        assert scores == sorted(scores, reverse=True)

    def test_scores_in_range(self, train_df):
        model = PopularityModel()
        model.fit(train_df)
        recs = model.recommend(user_id=0, n=10)
        assert all(0.0 <= r.score <= 1.0 for r in recs)

    def test_save_load(self, train_df, tmp_path):
        model = PopularityModel()
        model.fit(train_df)
        path = tmp_path / "pop.pkl"
        model.save(path)
        loaded = PopularityModel.load(path)
        orig_recs   = [r.item_id for r in model.recommend(0, n=5)]
        loaded_recs = [r.item_id for r in loaded.recommend(0, n=5)]
        assert orig_recs == loaded_recs


# ── SVDModel ──────────────────────────────────────────────────────────────────

class TestSVDModel:
    def test_fit_runs(self, train_df):
        model = SVDModel(n_factors=8, n_epochs=2)
        model.fit(train_df)
        assert model._is_fitted
        assert model.n_users > 0
        assert model.n_items > 0

    def test_recommend_returns_n_items(self, train_df):
        model = SVDModel(n_factors=8, n_epochs=2)
        model.fit(train_df)
        recs = model.recommend(user_id=0, n=5)
        assert len(recs) <= 5
        assert all(isinstance(r, ItemScore) for r in recs)

    def test_seen_items_excluded(self, train_df):
        model = SVDModel(n_factors=8, n_epochs=2)
        model.fit(train_df)
        seen = {0, 1, 2}
        recs = model.recommend(user_id=0, n=5, seen_items=seen)
        assert all(r.item_id not in seen for r in recs)

    def test_scores_in_range(self, train_df):
        model = SVDModel(n_factors=8, n_epochs=2)
        model.fit(train_df)
        recs = model.recommend(user_id=0, n=10)
        assert all(0.0 <= r.score <= 1.0 for r in recs)

    def test_score_single(self, train_df):
        model = SVDModel(n_factors=8, n_epochs=2)
        model.fit(train_df)
        s = model.score(user_id=0, item_id=0)
        assert 0.0 <= s <= 1.0

    def test_score_all_items_shape(self, train_df):
        model = SVDModel(n_factors=8, n_epochs=2)
        model.fit(train_df)
        all_scores = model.score_all_items(user_id=0)
        assert all_scores.shape == (model.n_items,)

    def test_user_vector_shape(self, train_df):
        model = SVDModel(n_factors=8, n_epochs=2)
        model.fit(train_df)
        vec = model.get_user_vector(user_id=0)
        if vec is not None:
            assert vec.shape == (8,)

    def test_save_load_parity(self, train_df, tmp_path):
        model = SVDModel(n_factors=8, n_epochs=2)
        model.fit(train_df)
        path = tmp_path / "svd.pkl"
        model.save(path)
        loaded = SVDModel.load(path)
        orig_score   = model.score(0, 0)
        loaded_score = loaded.score(0, 0)
        assert abs(orig_score - loaded_score) < 1e-5

    def test_unknown_user_returns_default(self, train_df):
        model = SVDModel(n_factors=8, n_epochs=2)
        model.fit(train_df)
        s = model.score(user_id=99999, item_id=0)
        assert 0.0 <= s <= 1.0


# ── ALSModel ──────────────────────────────────────────────────────────────────

class TestALSModel:
    def test_fit_runs(self, train_df):
        model = ALSModel(factors=8, iterations=3)
        model.fit(train_df, n_users=20, n_items=30)
        assert model._is_fitted

    def test_recommend_returns_n(self, train_df):
        model = ALSModel(factors=8, iterations=3)
        model.fit(train_df, n_users=20, n_items=30)
        recs = model.recommend(user_id=0, n=5)
        assert len(recs) <= 5

    def test_seen_items_excluded(self, train_df):
        model = ALSModel(factors=8, iterations=3)
        model.fit(train_df, n_users=20, n_items=30)
        seen = {0, 1, 2}
        recs = model.recommend(user_id=0, n=5, seen_items=seen)
        assert all(r.item_id not in seen for r in recs)

    def test_scores_in_range(self, train_df):
        model = ALSModel(factors=8, iterations=3)
        model.fit(train_df, n_users=20, n_items=30)
        recs = model.recommend(user_id=0, n=10)
        assert all(0.0 <= r.score <= 1.0 for r in recs)

    def test_score_single(self, train_df):
        model = ALSModel(factors=8, iterations=3)
        model.fit(train_df, n_users=20, n_items=30)
        s = model.score(0, 0)
        assert 0.0 <= s <= 1.0

    def test_user_vector_shape(self, train_df):
        model = ALSModel(factors=8, iterations=3)
        model.fit(train_df, n_users=20, n_items=30)
        vec = model.get_user_vector(0)
        assert vec.shape == (8,)

    def test_save_load_parity(self, train_df, tmp_path):
        model = ALSModel(factors=8, iterations=3)
        model.fit(train_df, n_users=20, n_items=30)
        path = tmp_path / "als.pkl"
        model.save(path)
        loaded = ALSModel.load(path)
        orig   = model.score(0, 0)
        loaded_s = loaded.score(0, 0)
        assert abs(orig - loaded_s) < 1e-5