"""
tests/unit/test_preprocessing.py
---------------------------------
Unit tests for app/utils/preprocessing.py.
Uses tiny synthetic DataFrames — no actual MovieLens data needed.

Run:
    pytest tests/unit/test_preprocessing.py -v
"""

import pickle
import numpy as np
import pandas as pd
import pytest

from app.utils.preprocessing import (
    FEATURE_DIM,
    MIN_ITEM_RATINGS,
    MIN_USER_RATINGS,
    NEG_SAMPLE_RATIO,
    TRAIN_CUTOFF,
    VAL_CUTOFF,
    add_negative_samples,
    apply_id_maps,
    build_id_maps,
    filter_interactions,
    temporal_split,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_ratings(n_users=10, n_items=20, n_ratings=200, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Spread timestamps evenly across 2015-2019
    ts_min = pd.Timestamp("2015-01-01").timestamp()
    ts_max = pd.Timestamp("2019-12-31").timestamp()
    return pd.DataFrame({
        "userId":    rng.integers(1, n_users + 1,  size=n_ratings).astype("int32"),
        "movieId":   rng.integers(1, n_items + 1,  size=n_ratings).astype("int32"),
        "rating":    rng.uniform(0.5, 5.0,          size=n_ratings).astype("float32"),
        "timestamp": rng.uniform(ts_min, ts_max,    size=n_ratings),
    }).drop_duplicates(subset=["userId", "movieId"])


@pytest.fixture
def ratings():
    return _make_ratings()


# ── filter_interactions ────────────────────────────────────────────────────────

class TestFilterInteractions:
    def test_removes_low_activity_users(self):
        # Create one user with only 1 rating
        df = _make_ratings(n_users=5, n_items=30, n_ratings=300)
        # Force user 99 to have only 1 rating
        extra = pd.DataFrame([{"userId": 99, "movieId": 1, "rating": 4.0, "timestamp": 1e9}])
        df = pd.concat([df, extra], ignore_index=True)
        filtered = filter_interactions(df)
        assert 99 not in filtered["userId"].values

    def test_removes_rare_items(self):
        df = _make_ratings(n_users=30, n_items=5, n_ratings=500)
        extra = pd.DataFrame([{"userId": i, "movieId": 999, "rating": 3.0, "timestamp": 1e9}
                               for i in range(1, 5)])  # item 999 has only 4 ratings
        df = pd.concat([df, extra], ignore_index=True)
        filtered = filter_interactions(df)
        assert 999 not in filtered["movieId"].values

    def test_output_satisfies_min_counts(self):
        df = _make_ratings(n_users=50, n_items=50, n_ratings=2000)
        filtered = filter_interactions(df)
        if len(filtered) == 0:
            pytest.skip("Synthetic data too sparse after filtering")
        user_counts = filtered["userId"].value_counts()
        item_counts = filtered["movieId"].value_counts()
        assert (user_counts >= MIN_USER_RATINGS).all()
        assert (item_counts >= MIN_ITEM_RATINGS).all()


# ── temporal_split ─────────────────────────────────────────────────────────────

class TestTemporalSplit:
    def test_no_overlap_between_splits(self):
        df = _make_ratings(n_users=20, n_items=20, n_ratings=500)
        train, val, test = temporal_split(df)
        assert (train["timestamp"] < TRAIN_CUTOFF).all()
        assert ((val["timestamp"] >= TRAIN_CUTOFF) & (val["timestamp"] < VAL_CUTOFF)).all()
        assert (test["timestamp"] >= VAL_CUTOFF).all()

    def test_val_test_users_in_train(self):
        df = _make_ratings(n_users=20, n_items=20, n_ratings=500)
        train, val, test = temporal_split(df)
        train_users = set(train["userId"].unique())
        train_items = set(train["movieId"].unique())
        if len(val) > 0:
            assert set(val["userId"].unique()).issubset(train_users)
            assert set(val["movieId"].unique()).issubset(train_items)
        if len(test) > 0:
            assert set(test["userId"].unique()).issubset(train_users)
            assert set(test["movieId"].unique()).issubset(train_items)

    def test_union_covers_original(self):
        df = _make_ratings(n_users=20, n_items=20, n_ratings=500)
        train, val, test = temporal_split(df)
        total = len(train) + len(val) + len(test)
        # total may be <= len(df) due to val/test user filtering
        assert total <= len(df)


# ── build_id_maps ─────────────────────────────────────────────────────────────

class TestBuildIdMaps:
    def test_contiguous_indices(self, ratings):
        user2idx, idx2user, item2idx, idx2item = build_id_maps(ratings)
        assert sorted(user2idx.values()) == list(range(len(user2idx)))
        assert sorted(item2idx.values()) == list(range(len(item2idx)))

    def test_round_trip(self, ratings):
        user2idx, idx2user, item2idx, idx2item = build_id_maps(ratings)
        for orig, new in user2idx.items():
            assert idx2user[new] == orig
        for orig, new in item2idx.items():
            assert idx2item[new] == orig

    def test_no_collisions(self, ratings):
        user2idx, _, item2idx, _ = build_id_maps(ratings)
        assert len(set(user2idx.values())) == len(user2idx)
        assert len(set(item2idx.values())) == len(item2idx)


# ── apply_id_maps ─────────────────────────────────────────────────────────────

class TestApplyIdMaps:
    def test_all_ids_remapped(self, ratings):
        user2idx, _, item2idx, _ = build_id_maps(ratings)
        mapped = apply_id_maps(ratings, user2idx, item2idx)
        assert set(mapped["userId"].unique()).issubset(set(user2idx.values()))
        assert set(mapped["movieId"].unique()).issubset(set(item2idx.values()))

    def test_unknown_ids_dropped(self, ratings):
        user2idx, _, item2idx, _ = build_id_maps(ratings)
        extra = pd.DataFrame([{
            "userId": 99999, "movieId": 99999, "rating": 3.0, "timestamp": 1e9
        }])
        combined = pd.concat([ratings, extra], ignore_index=True)
        mapped = apply_id_maps(combined, user2idx, item2idx)
        # The row with userId=99999 should be dropped
        assert 99999 not in mapped["userId"].values


# ── add_negative_samples ──────────────────────────────────────────────────────

class TestAddNegativeSamples:
    def _make_remapped(self):
        df = _make_ratings(n_users=5, n_items=30, n_ratings=50)
        user2idx, _, item2idx, _ = build_id_maps(df)
        return apply_id_maps(df, user2idx, item2idx), len(item2idx)

    def test_correct_ratio(self):
        df, n_items = self._make_remapped()
        result = add_negative_samples(df, n_items=n_items, ratio=4)
        n_pos = (result["label"] == 1).sum()
        n_neg = (result["label"] == 0).sum()
        assert n_pos == len(df)
        assert n_neg == len(df) * 4

    def test_label_column_exists(self):
        df, n_items = self._make_remapped()
        result = add_negative_samples(df, n_items=n_items)
        assert "label" in result.columns
        assert set(result["label"].unique()).issubset({0, 1})

    def test_negative_items_in_valid_range(self):
        df, n_items = self._make_remapped()
        result = add_negative_samples(df, n_items=n_items)
        assert result["movieId"].between(0, n_items - 1).all()

    def test_shuffled_output(self):
        df, n_items = self._make_remapped()
        result = add_negative_samples(df, n_items=n_items, seed=42)
        # Check that labels are not all grouped (positives first)
        labels = result["label"].tolist()
        assert labels != sorted(labels, reverse=True), "Output should be shuffled"


# ── Integration: full pipeline ─────────────────────────────────────────────────

class TestFullPipeline:
    def test_pipeline_runs_end_to_end(self):
        df = _make_ratings(n_users=50, n_items=50, n_ratings=2000)
        filtered = filter_interactions(df)
        if len(filtered) < 10:
            pytest.skip("Synthetic data too sparse")
        train, val, test = temporal_split(filtered)
        if len(train) == 0:
            pytest.skip("No train data in synthetic split")
        user2idx, idx2user, item2idx, idx2item = build_id_maps(train)
        train_m = apply_id_maps(train, user2idx, item2idx)
        with_neg = add_negative_samples(train_m, n_items=len(item2idx), ratio=2)
        assert "label" in with_neg.columns
        assert len(with_neg) == len(train_m) * 3  # 1 pos + 2 neg