"""
tests/unit/test_content_based.py
---------------------------------
Unit tests for app/models/content_based.py
No MovieLens data needed — all synthetic.

Run:
    pytest tests/unit/test_content_based.py -v
"""

import numpy as np
import pytest
import torch

from app.models.content_based import (
    ContentBasedModel,
    ContrastiveLoss,
    ItemEmbeddingMLP,
    PairDataset,
    build_training_pairs,
)
from app.models.base import ItemScore


# ── Fixtures ──────────────────────────────────────────────────────────────────

INPUT_DIM  = 1149
EMBED_DIM  = 16    # small for tests
N_ITEMS    = 50


@pytest.fixture(scope="module")
def item_features():
    rng = np.random.default_rng(42)
    feats = rng.standard_normal((N_ITEMS, INPUT_DIM)).astype(np.float32)
    # Make genre block (cols 1128:1148) proper one-hots
    feats[:, 1128:1148] = 0.0
    for i in range(N_ITEMS):
        genre_idx = i % 20
        feats[i, 1128 + genre_idx] = 1.0
    return feats


@pytest.fixture(scope="module")
def tiny_mlp():
    return ItemEmbeddingMLP(input_dim=INPUT_DIM, embed_dim=EMBED_DIM)


# ── ItemEmbeddingMLP ──────────────────────────────────────────────────────────

class TestItemEmbeddingMLP:
    def test_output_shape(self, tiny_mlp):
        x   = torch.randn(8, INPUT_DIM)
        out = tiny_mlp(x)
        assert out.shape == (8, EMBED_DIM)

    def test_output_l2_normalised(self, tiny_mlp):
        x     = torch.randn(32, INPUT_DIM)
        out   = tiny_mlp(x)
        norms = out.norm(dim=1)
        assert torch.allclose(norms, torch.ones(32), atol=1e-5)

    def test_batch_size_one(self, tiny_mlp):
        x   = torch.randn(1, INPUT_DIM)
        out = tiny_mlp(x)
        assert out.shape == (1, EMBED_DIM)

    def test_grad_flows(self, tiny_mlp):
        x    = torch.randn(4, INPUT_DIM)
        out  = tiny_mlp(x)
        loss = out.sum()
        loss.backward()
        for p in tiny_mlp.parameters():
            assert p.grad is not None


# ── ContrastiveLoss ───────────────────────────────────────────────────────────

class TestContrastiveLoss:
    def test_positive_pair_identical_vectors_zero_loss(self):
        crit   = ContrastiveLoss(margin=1.0)
        emb    = torch.randn(4, EMBED_DIM)
        emb_n  = torch.nn.functional.normalize(emb, dim=1)
        labels = torch.ones(4)
        loss   = crit(emb_n, emb_n, labels)
        assert loss.item() < 1e-5

    def test_negative_pair_dissimilar_low_loss(self):
        crit  = ContrastiveLoss(margin=1.0)
        # Orthogonal embeddings → distance = sqrt(2) > margin=1.0 → loss~0
        a = torch.nn.functional.normalize(torch.eye(4, EMBED_DIM), dim=1)
        b = torch.nn.functional.normalize(-torch.eye(4, EMBED_DIM), dim=1)
        labels = torch.zeros(4)
        loss = crit(a, b, labels)
        assert loss.item() < 0.1

    def test_loss_nonnegative(self):
        crit   = ContrastiveLoss(margin=1.0)
        a      = torch.randn(8, EMBED_DIM)
        b      = torch.randn(8, EMBED_DIM)
        labels = torch.randint(0, 2, (8,)).float()
        loss   = crit(a, b, labels)
        assert loss.item() >= 0.0

    def test_loss_is_scalar(self):
        crit   = ContrastiveLoss()
        a      = torch.randn(4, EMBED_DIM)
        b      = torch.randn(4, EMBED_DIM)
        labels = torch.ones(4)
        loss   = crit(a, b, labels)
        assert loss.shape == torch.Size([])


# ── build_training_pairs ──────────────────────────────────────────────────────

class TestBuildTrainingPairs:
    def test_returns_pairs(self, item_features):
        genre_cols = [f"genre_{i}" for i in range(20)]
        pairs = build_training_pairs(
            item_features, genre_cols,
            min_shared=1, neg_ratio=2, max_pairs=200, seed=0,
        )
        assert len(pairs) > 0

    def test_labels_binary(self, item_features):
        genre_cols = [f"genre_{i}" for i in range(20)]
        pairs = build_training_pairs(
            item_features, genre_cols,
            min_shared=1, neg_ratio=2, max_pairs=200, seed=0,
        )
        labels = {p[2] for p in pairs}
        assert labels.issubset({0, 1})

    def test_no_self_pairs(self, item_features):
        genre_cols = [f"genre_{i}" for i in range(20)]
        pairs = build_training_pairs(
            item_features, genre_cols,
            min_shared=1, neg_ratio=2, max_pairs=200, seed=0,
        )
        assert all(a != b for a, b, _ in pairs)

    def test_indices_in_range(self, item_features):
        genre_cols = [f"genre_{i}" for i in range(20)]
        pairs = build_training_pairs(
            item_features, genre_cols,
            min_shared=1, neg_ratio=2, max_pairs=200, seed=0,
        )
        for a, b, _ in pairs:
            assert 0 <= a < N_ITEMS
            assert 0 <= b < N_ITEMS


# ── PairDataset ───────────────────────────────────────────────────────────────

class TestPairDataset:
    def test_len(self, item_features):
        pairs = [(0, 1, 1), (2, 3, 0), (4, 5, 1)]
        ds    = PairDataset(item_features, pairs)
        assert len(ds) == 3

    def test_getitem_shapes(self, item_features):
        pairs = [(0, 1, 1), (2, 3, 0)]
        ds    = PairDataset(item_features, pairs)
        fa, fb, label = ds[0]
        assert fa.shape == (INPUT_DIM,)
        assert fb.shape == (INPUT_DIM,)
        assert label.shape == torch.Size([])

    def test_label_values(self, item_features):
        pairs = [(0, 1, 1), (2, 3, 0)]
        ds    = PairDataset(item_features, pairs)
        _, _, l0 = ds[0]
        _, _, l1 = ds[1]
        assert l0.item() == 1.0
        assert l1.item() == 0.0


# ── ContentBasedModel ─────────────────────────────────────────────────────────

class TestContentBasedModel:

    @pytest.fixture
    def fitted_model(self, item_features):
        mlp = ItemEmbeddingMLP(input_dim=INPUT_DIM, embed_dim=EMBED_DIM)
        cb  = ContentBasedModel()
        cb._mlp = mlp
        cb.embed_dim = EMBED_DIM
        cb.build_embeddings(item_features, device="cpu", batch_size=16)
        return cb

    def test_embeddings_shape(self, fitted_model):
        assert fitted_model._embeddings.shape == (N_ITEMS, EMBED_DIM)

    def test_embeddings_l2_normalised(self, fitted_model):
        norms = np.linalg.norm(fitted_model._embeddings, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    def test_get_similar_returns_n(self, fitted_model):
        sims = fitted_model.get_similar(item_id=0, n=5)
        assert len(sims) == 5
        assert all(isinstance(s, ItemScore) for s in sims)

    def test_get_similar_excludes_self(self, fitted_model):
        sims = fitted_model.get_similar(item_id=0, n=5, exclude_self=True)
        assert all(s.item_id != 0 for s in sims)

    def test_get_similar_scores_descending(self, fitted_model):
        sims   = fitted_model.get_similar(item_id=0, n=10)
        scores = [s.score for s in sims]
        assert scores == sorted(scores, reverse=True)

    def test_score_items_for_user_vector(self, fitted_model):
        user_vec = np.random.randn(EMBED_DIM).astype(np.float32)
        recs     = fitted_model.score_items_for_user_vector(user_vec, n=5)
        assert len(recs) == 5
        assert all(0.0 <= r.score <= 1.0 for r in recs)

    def test_seen_items_excluded(self, fitted_model):
        user_vec  = np.random.randn(EMBED_DIM).astype(np.float32)
        seen      = {0, 1, 2, 3, 4}
        recs      = fitted_model.score_items_for_user_vector(user_vec, seen_items=seen, n=5)
        rec_ids   = {r.item_id for r in recs}
        assert rec_ids.isdisjoint(seen)

    def test_get_embedding_shape(self, fitted_model):
        emb = fitted_model.get_embedding(0)
        assert emb is not None
        assert emb.shape == (EMBED_DIM,)

    def test_save_load_parity(self, fitted_model, tmp_path):
        path = tmp_path / "cb_test.pt"
        fitted_model.save(path)
        loaded = ContentBasedModel.load(path)
        orig_sim   = fitted_model.get_similar(0, n=3)
        loaded_sim = loaded.get_similar(0, n=3)
        assert [s.item_id for s in orig_sim] == [s.item_id for s in loaded_sim]
        for o, l in zip(orig_sim, loaded_sim):
            assert abs(o.score - l.score) < 1e-5