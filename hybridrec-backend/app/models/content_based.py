"""
app/models/content_based.py
----------------------------
Item embedding model — maps 1149-d item feature vectors to a 128-d
normalised embedding space via a 3-layer MLP.

Architecture:
    Input (1149) → Linear(512) → ReLU → Dropout(0.3)
                 → Linear(256) → ReLU → Dropout(0.2)
                 → Linear(128) → L2Normalize
                 → 128-d unit-norm embedding

Training objective: Contrastive loss (margin=1.0)
    - Positive pairs : items sharing >= MIN_SHARED_GENRES genres
    - Negative pairs : items sharing 0 genres

After training, all item embeddings are pre-computed and cached
as a (n_items × 128) numpy matrix for O(1) lookup at inference.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.models.base import BaseRecommender, ItemScore

logger = logging.getLogger("hybridrec.models.content_based")

EMBED_DIM    = 128
INPUT_DIM    = 1149
MIN_SHARED_GENRES = 3


# ── MLP Architecture ──────────────────────────────────────────────────────────

class ItemEmbeddingMLP(nn.Module):
    """
    Maps a 1149-d item feature vector to a 128-d L2-normalised embedding.
    """

    def __init__(self, input_dim: int = INPUT_DIM, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (batch, input_dim) float tensor
        Returns:
            (batch, embed_dim) L2-normalised embedding
        """
        out = self.net(x)
        return F.normalize(out, p=2, dim=1)


# ── Contrastive Loss ──────────────────────────────────────────────────────────

class ContrastiveLoss(nn.Module):
    """
    Classic contrastive loss (Hadsell et al., 2006).

    For positive pairs  (label=1): loss = d²
    For negative pairs  (label=0): loss = max(0, margin - d)²

    where d = euclidean distance between the two embeddings.
    """

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(
        self,
        emb_a: torch.Tensor,
        emb_b: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            emb_a  : (batch, embed_dim)
            emb_b  : (batch, embed_dim)
            labels : (batch,) — 1 for positive pair, 0 for negative
        """
        dist = F.pairwise_distance(emb_a, emb_b, p=2)
        pos_loss = labels.float() * dist.pow(2)
        neg_loss = (1 - labels.float()) * F.relu(self.margin - dist).pow(2)
        return (pos_loss + neg_loss).mean()


# ── Pair Dataset ──────────────────────────────────────────────────────────────

class PairDataset(torch.utils.data.Dataset):
    """
    Dataset of (item_a_features, item_b_features, label) triplets.
    Built once from item_features before training.
    """

    def __init__(
        self,
        features: np.ndarray,
        pairs: List[Tuple[int, int, int]],
    ):
        """
        Args:
            features : (n_items, 1149) numpy array
            pairs    : list of (idx_a, idx_b, label) — label 1=positive, 0=negative
        """
        self.features = torch.from_numpy(features).float()
        self.pairs    = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        a, b, label = self.pairs[idx]
        return self.features[a], self.features[b], torch.tensor(label, dtype=torch.float32)


# ── Pair builder ──────────────────────────────────────────────────────────────

def build_training_pairs(
    item_features: np.ndarray,
    genre_cols: List[str],
    min_shared: int = MIN_SHARED_GENRES,
    neg_ratio: int = 3,
    max_pairs: int = 500_000,
    seed: int = 42,
) -> List[Tuple[int, int, int]]:
    """
    Build positive and negative (item_a, item_b, label) training pairs.

    Positive pair  : items sharing >= min_shared genres   → label 1
    Negative pair  : items sharing 0 genres               → label 0
    neg_ratio      : negative pairs per positive pair

    Args:
        item_features : (n_items, 1149) array — first 1128 cols are genome,
                        next 20 are genre one-hots, last 1 is year_norm.
        genre_cols    : list of genre column names (length 20), used to
                        identify genre block inside item_features.
        min_shared    : min shared genres for a positive pair.
        neg_ratio     : negatives per positive.
        max_pairs     : cap total pairs (keeps memory manageable).
        seed          : RNG seed.

    Returns:
        List of (idx_a, idx_b, label) tuples.
    """
    rng = np.random.default_rng(seed)
    n_items = len(item_features)

    # Genre block is columns 1128..1147  (20 genre one-hots)
    # Find the start index of genre columns
    genome_dim = 1128
    genre_matrix = item_features[:, genome_dim : genome_dim + 20].astype(np.float32)
    # genre_matrix shape: (n_items, 20)

    logger.info("Building training pairs from %d items...", n_items)

    # ── Sample candidate item pairs randomly ──────────────────────────────────
    # Rather than iterating all O(n²) pairs, sample candidate pairs
    n_sample = min(max_pairs * (neg_ratio + 1) * 2, 2_000_000)
    idx_a = rng.integers(0, n_items, size=n_sample)
    idx_b = rng.integers(0, n_items, size=n_sample)

    # Remove self-pairs
    mask = idx_a != idx_b
    idx_a, idx_b = idx_a[mask], idx_b[mask]

    # Compute shared genre counts
    shared = (genre_matrix[idx_a] * genre_matrix[idx_b]).sum(axis=1)

    pos_mask = shared >= min_shared
    neg_mask = shared == 0

    pos_pairs = list(zip(idx_a[pos_mask].tolist(), idx_b[pos_mask].tolist()))
    neg_pairs = list(zip(idx_a[neg_mask].tolist(), idx_b[neg_mask].tolist()))

    # Balance: keep up to max_pairs // (neg_ratio + 1) positives
    max_pos = max_pairs // (neg_ratio + 1)
    max_neg = max_pos * neg_ratio

    if len(pos_pairs) > max_pos:
        indices = rng.choice(len(pos_pairs), size=max_pos, replace=False)
        pos_pairs = [pos_pairs[i] for i in indices]
    if len(neg_pairs) > max_neg:
        indices = rng.choice(len(neg_pairs), size=max_neg, replace=False)
        neg_pairs = [neg_pairs[i] for i in indices]

    pairs = [(a, b, 1) for a, b in pos_pairs] + [(a, b, 0) for a, b in neg_pairs]
    rng.shuffle(pairs)

    logger.info(
        "Built %d pairs: %d positive, %d negative",
        len(pairs), len(pos_pairs), len(neg_pairs),
    )
    return pairs


# ── ContentBasedModel — inference wrapper ─────────────────────────────────────

class ContentBasedModel(BaseRecommender):
    """
    Wraps a trained ItemEmbeddingMLP.

    At construction or load time, pre-computes embeddings for all items
    and stores them as a (n_items × 128) numpy matrix for fast cosine
    similarity lookup.
    """

    def __init__(self):
        self._mlp: Optional[ItemEmbeddingMLP] = None
        self._embeddings: Optional[np.ndarray] = None   # (n_items, 128)
        self._is_fitted = False
        self.n_items = 0
        self.embed_dim = EMBED_DIM

    def build_embeddings(
        self,
        item_features: np.ndarray,
        device: str = "cpu",
        batch_size: int = 2048,
    ) -> None:
        """
        Pre-compute L2-normalised embeddings for all items.
        Call once after loading a trained MLP checkpoint.

        Args:
            item_features : (n_items, 1149) numpy float32 array
            device        : "cpu" or "cuda"
            batch_size    : items processed per forward pass
        """
        assert self._mlp is not None, "MLP not loaded"
        self._mlp.eval()
        dev = torch.device(device)
        self._mlp.to(dev)

        feat_tensor = torch.from_numpy(item_features.astype(np.float32))
        all_embeddings = []

        with torch.no_grad():
            for start in range(0, len(feat_tensor), batch_size):
                batch = feat_tensor[start : start + batch_size].to(dev)
                emb   = self._mlp(batch)
                all_embeddings.append(emb.cpu().numpy())

        self._embeddings = np.vstack(all_embeddings)   # (n_items, 128)
        self.n_items     = len(self._embeddings)
        self._is_fitted  = True
        logger.info(
            "Built item embeddings: shape=%s, dtype=%s",
            self._embeddings.shape, self._embeddings.dtype,
        )

    # ── BaseRecommender interface ──────────────────────────────────────────────

    def score(self, user_id: int, item_id: int) -> float:
        raise NotImplementedError(
            "ContentBasedModel does not support user-based scoring. "
            "Use get_similar() for item-to-item similarity, or "
            "score_items_for_user_vector() for CF-hybrid scoring."
        )

    def recommend(self, user_id: int, n: int = 10,
                  seen_items: Optional[set] = None) -> List[ItemScore]:
        raise NotImplementedError(
            "ContentBasedModel requires a user latent vector. "
            "Use score_items_for_user_vector() instead."
        )

    def score_items_for_user_vector(
        self,
        user_vector: np.ndarray,
        seen_items: Optional[set] = None,
        n: int = 10,
    ) -> List[ItemScore]:
        """
        Score all items by cosine similarity to a user latent vector.
        Used by the Hybrid model (Phase 4) and Cold Start (Phase 5).

        Args:
            user_vector : (128,) or (embed_dim,) unit-norm vector
            seen_items  : set of item indices to exclude
            n           : number of results to return

        Returns:
            Top-n ItemScore sorted descending by cosine similarity.
        """
        if not self._is_fitted:
            raise RuntimeError("Call build_embeddings() first.")

        user_vector = np.asarray(user_vector, dtype=np.float32).reshape(-1)

        if user_vector.shape[0] != self.embed_dim:
            logger.warning(
                "User vector dim %d does not match content embedding dim %d; "
                "padding/truncating for scoring.",
                user_vector.shape[0],
                self.embed_dim,
            )
            if user_vector.shape[0] < self.embed_dim:
                user_vector = np.pad(
                    user_vector,
                    (0, self.embed_dim - user_vector.shape[0]),
                    mode="constant",
                )
            else:
                user_vector = user_vector[: self.embed_dim]

        # Normalise user vector
        norm = np.linalg.norm(user_vector)
        if norm < 1e-8:
            return []
        uv = user_vector / norm  # (128,)

        assert self._embeddings is not None, "Embeddings not built"

        # Cosine similarity = dot product (embeddings already L2 normalised)
        sims = self._embeddings @ uv   # (n_items,)

        seen = seen_items or set()
        results = []
        for item_id in np.argsort(sims)[::-1]:
            if int(item_id) in seen:
                continue
            results.append(ItemScore(item_id=int(item_id), score=float(sims[item_id])))
            if len(results) >= n:
                break
        return results

    def get_similar(
        self,
        item_id: int,
        n: int = 10,
        exclude_self: bool = True,
    ) -> List[ItemScore]:
        """
        Return n most similar items to item_id by cosine similarity.

        Args:
            item_id      : internal 0-indexed item index
            n            : number of results
            exclude_self : exclude the query item from results

        Returns:
            List[ItemScore] sorted descending by similarity score.
        """
        if not self._is_fitted:
            raise RuntimeError("Call build_embeddings() first.")
        if item_id < 0 or item_id >= self.n_items:
            return []

        assert self._embeddings is not None, "Embeddings not built"

        query_vec = self._embeddings[item_id]   # (128,) already normalised
        sims      = self._embeddings @ query_vec  # (n_items,)

        results = []
        for idx in np.argsort(sims)[::-1]:
            if exclude_self and int(idx) == item_id:
                continue
            results.append(ItemScore(item_id=int(idx), score=float(sims[idx])))
            if len(results) >= n:
                break
        return results

    def get_embedding(self, item_id: int) -> Optional[np.ndarray]:
        """Return the 128-d embedding vector for a single item."""
        if not self._is_fitted or item_id >= self.n_items or self._embeddings is None:
            return None
        return self._embeddings[item_id].copy()

    def get_all_embeddings(self) -> Optional[np.ndarray]:
        """Return the full (n_items × 128) embedding matrix."""
        return self._embeddings

    # ── Save / Load ────────────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        """Save MLP weights + pre-computed embeddings to a single .pt file."""
        assert self._mlp is not None, "MLP is not loaded"
        assert self._embeddings is not None, "Embeddings not built"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "mlp_state_dict": self._mlp.state_dict(),
                "mlp_input_dim":  self._mlp.input_dim,
                "mlp_embed_dim":  self._mlp.embed_dim,
                "embeddings":     torch.as_tensor(self._embeddings, dtype=torch.float32),
                "n_items":        self.n_items,
            },
            path,
        )
        logger.info("Saved ContentBasedModel → %s", path)

    @classmethod
    def load(cls, path: Path) -> "ContentBasedModel":
        """Load model from checkpoint. Embeddings are restored from file."""
        data = torch.load(path, map_location="cpu")
        mlp  = ItemEmbeddingMLP(
            input_dim=data["mlp_input_dim"],
            embed_dim=data["mlp_embed_dim"],
        )
        mlp.load_state_dict(data["mlp_state_dict"])
        mlp.eval()

        m = cls()
        m._mlp        = mlp
        m._embeddings = data["embeddings"].cpu().numpy()
        m.n_items     = data["n_items"]
        m.embed_dim   = data["mlp_embed_dim"]
        m._is_fitted  = True
        logger.info(
            "Loaded ContentBasedModel from %s — n_items=%d", path, m.n_items
        )
        return m