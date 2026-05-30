"""
app/models/hybrid.py
---------------------
Hybrid fusion layer combining Collaborative Filtering (SVD)
and Content-Based (MLP embeddings) signals.

Two strategies:
  Strategy A — Weighted Blend:
      score = α * cf_score + (1-α) * cb_score
      α grid-searched on val set.

  Strategy B — Neural Fusion:
      Input: [cf_score, cb_score, user_activity_bin, item_popularity_bin]  (4-d)
      → Linear(4,16) → ReLU → Linear(16,1) → Sigmoid
      Trained end-to-end with BPR loss on val interactions.
"""

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.models.base import BaseRecommender, ItemScore

logger = logging.getLogger("hybridrec.models.hybrid")


def _align_vector(vector: np.ndarray, target_dim: int) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    if vector.shape[0] < target_dim:
        return np.pad(vector, (0, target_dim - vector.shape[0]), mode="constant")
    if vector.shape[0] > target_dim:
        return vector[:target_dim]
    return vector


# ── Strategy A — Weighted Blend ───────────────────────────────────────────────

class WeightedHybridModel(BaseRecommender):
    """
    Linearly interpolates CF and CB scores.
        final_score = α * cf_score + (1-α) * cb_score

    α is found by grid search on the validation set.
    """

    def __init__(self, alpha: float = 0.5):
        self.alpha    = alpha          # weight for CF score
        self._cf_model  = None
        self._cb_model  = None
        self._user_activity: Optional[Dict[int, int]] = None   # {user_idx → n_ratings}
        self._item_popularity: Optional[Dict[int, int]] = None # {item_idx → n_ratings}
        self._is_fitted = False

    def init(self, cf_model, cb_model,
         user_activity: Dict[int, int],
         item_popularity: Dict[int, int]) -> "WeightedHybridModel":
        self._cf_model       = cf_model
        self._cb_model       = cb_model
        self._user_activity  = user_activity
        self._item_popularity = item_popularity
        self._is_fitted      = True

        # Pre-build inner→external ID map once at init (avoids per-request loop)
        self._inner_to_ext = {}
        for inner_iid in range(cf_model.n_items):
            try:
                ext_id = int(cf_model._trainset.to_raw_iid(inner_iid))
                self._inner_to_ext[inner_iid] = ext_id
            except Exception:
                pass

        logger.info("WeightedHybridModel initialised (alpha=%.2f)", self.alpha)
        return self

    # ── BaseRecommender interface ──────────────────────────────────────────────

    def score(self, user_id: int, item_id: int) -> float:
        if not self._is_fitted:
            raise RuntimeError("Call init() before score()")
        cf_s = self._cf_model.score(user_id, item_id)
        # CB score requires user vector from CF
        user_vec = self._cf_model.get_user_vector(user_id)
        if user_vec is None:
            return cf_s
        item_emb = self._cb_model.get_embedding(item_id)
        if item_emb is None:
            return cf_s
        uv_norm = _align_vector(user_vec, item_emb.shape[0])
        uv_norm = uv_norm / (np.linalg.norm(uv_norm) + 1e-8)
        cb_s = float(np.dot(uv_norm, item_emb))
        cb_s = (cb_s + 1.0) / 2.0   # cosine [-1,1] → [0,1]
        return self.alpha * cf_s + (1 - self.alpha) * cb_s

    def recommend(self, user_id: int, n: int = 10,
              seen_items: Optional[set] = None) -> List[ItemScore]:
        if not self._is_fitted:
            raise RuntimeError("Call init() before recommend()")

        seen = seen_items or set()
        embs = self._cb_model.get_all_embeddings()
        n_items = int(embs.shape[0]) if embs is not None else self._cb_model.n_items

        # CF scores — vectorised over all items
        cf_scores_inner = self._cf_model.score_all_items(user_id)  # (n_cf_items,) inner order

        # Build cf_scores aligned to external item indices [0..n_items)
        cf_scores = np.zeros(n_items, dtype=np.float32)
        for inner_iid, ext_id in self._inner_to_ext.items():
            if 0 <= ext_id < n_items:
                cf_scores[ext_id] = float(cf_scores_inner[inner_iid])

        # CB scores via user vector cosine similarity
        user_vec = self._cf_model.get_user_vector(user_id)
        if user_vec is not None and embs is not None:
            uv_norm = _align_vector(user_vec, embs.shape[1])
            uv_norm = uv_norm / (np.linalg.norm(uv_norm) + 1e-8)
            cb_scores = (embs @ uv_norm + 1.0) / 2.0        # [0,1]
        else:
            cb_scores = np.zeros(n_items, dtype=np.float32)

        combined = self.alpha * cf_scores + (1 - self.alpha) * cb_scores

        results = []
        for item_id in np.argsort(combined)[::-1]:
            if int(item_id) in seen:
                continue
            results.append(ItemScore(item_id=int(item_id), score=float(combined[item_id])))
            if len(results) >= n:
                break
        return results
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"alpha": self.alpha}, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved WeightedHybridModel (alpha=%.2f) → %s", self.alpha, path)

    @classmethod
    def load(cls, path: Path) -> "WeightedHybridModel":
        with open(path, "rb") as f:
            data = pickle.load(f)
        m = cls(alpha=data["alpha"])
        logger.info("Loaded WeightedHybridModel (alpha=%.2f) from %s", m.alpha, path)
        return m


# ── Strategy B — Neural Fusion MLP ────────────────────────────────────────────

class FusionMLP(nn.Module):
    """
    Small MLP that learns to combine CF and CB signals.

    Input features (4-d):
        [cf_score, cb_score, user_activity_bin (0-3), item_popularity_bin (0-3)]

    Output: single scalar in (0,1) — final relevance score.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 4)  →  (batch, 1)"""
        return self.net(x)


class NeuralHybridModel(BaseRecommender):
    """
    Neural fusion: learns α dynamically per (user, item) context.
    Trained with BPR loss on validation positive/negative pairs.
    """

    # Activity / popularity bins (number of ratings → bin 0..3)
    _ACTIVITY_BINS   = [0, 20, 50, 200]    # < 20 → 0, 20-50 → 1, 50-200 → 2, ≥200 → 3
    _POPULARITY_BINS = [0, 10, 50, 200]    # < 10 → 0, 10-50 → 1, 50-200 → 2, ≥200 → 3

    def __init__(self):
        self._mlp: Optional[FusionMLP] = None
        self._cf_model  = None
        self._cb_model  = None
        self._user_activity: Optional[Dict[int, int]] = None
        self._item_popularity: Optional[Dict[int, int]] = None
        self._is_fitted = False
        self.n_items    = 0

    def init(self, cf_model, cb_model,
         user_activity: Dict[int, int],
         item_popularity: Dict[int, int],
         mlp: Optional[FusionMLP] = None) -> "NeuralHybridModel":
        self._cf_model        = cf_model
        self._cb_model        = cb_model
        self._user_activity   = user_activity
        self._item_popularity = item_popularity
        self._mlp             = mlp or FusionMLP()
        self.n_items          = cb_model.n_items
        self._is_fitted       = True

        # Pre-build inner→external ID map once at init
        self._inner_to_ext = {}
        for inner_iid in range(cf_model.n_items):
            try:
                ext_id = int(cf_model._trainset.to_raw_iid(inner_iid))
                self._inner_to_ext[inner_iid] = ext_id
            except Exception:
                pass

        return self

    # ── Feature builder ────────────────────────────────────────────────────────

    @staticmethod
    def _bin(value: int, bins: List[int]) -> float:
        """Map a count value to a normalised bin index in [0,1]."""
        for i, threshold in enumerate(reversed(bins)):
            if value >= threshold:
                return float(len(bins) - 1 - i) / max(len(bins) - 1, 1)
        return 0.0

    def _build_features(
        self,
        user_id: int,
        cf_scores_inner: np.ndarray,   # (n_cf_items,) in inner-id order — kept for compat
        cb_scores: np.ndarray,          # (n_items,) in external-id order
        item_ids: List[int],
            ) -> torch.Tensor:
        u_act = self._user_activity.get(user_id, 0) if self._user_activity else 0
        u_bin = self._bin(u_act, self._ACTIVITY_BINS)

        rows = []
        for ext_id in item_ids:
            # CF score — look up via trainset
            try:
                inner_iid = self._cf_model._trainset.to_inner_iid(str(ext_id))
                cf_s = float(cf_scores_inner[inner_iid])
            except Exception:
                cf_s = 0.0

            cb_s  = float(cb_scores[ext_id]) if ext_id < len(cb_scores) else 0.0
            i_pop = self._item_popularity.get(ext_id, 0) if self._item_popularity else 0
            i_bin = self._bin(i_pop, self._POPULARITY_BINS)
            rows.append([cf_s, cb_s, u_bin, i_bin])

        return torch.tensor(rows, dtype=torch.float32)
    # ── BaseRecommender interface ──────────────────────────────────────────────

    def score(self, user_id: int, item_id: int) -> float:
        if not self._is_fitted:
            raise RuntimeError("Call init() before score()")
        cf_scores = self._cf_model.score_all_items(user_id)
        user_vec  = self._cf_model.get_user_vector(user_id)
        if user_vec is not None:
            embs     = self._cb_model.get_all_embeddings()
            uv_norm  = user_vec / (np.linalg.norm(user_vec) + 1e-8)
            cb_raw   = (embs @ uv_norm + 1.0) / 2.0
        else:
            cb_raw = np.zeros(self.n_items)

        feats = self._build_features(user_id, cf_scores, cb_raw, [item_id])
        self._mlp.eval()
        with torch.no_grad():
            return float(self._mlp(feats)[0, 0])

    def recommend(self, user_id: int, n: int = 10,
              seen_items: Optional[set] = None,
              candidate_size: int = 500) -> List[ItemScore]:
        if not self._is_fitted:
            raise RuntimeError("Call init() before recommend()")

        seen = seen_items or set()

        # Stage 1: fast candidate retrieval
        cf_scores_inner = self._cf_model.score_all_items(user_id)
        n_items = self.n_items

        # Align CF scores to external item indices
        cf_scores = np.zeros(n_items, dtype=np.float32)
        for inner_iid, ext_id in self._inner_to_ext.items():
            if 0 <= ext_id < n_items:
                cf_scores[ext_id] = float(cf_scores_inner[inner_iid])

        user_vec = self._cf_model.get_user_vector(user_id)
        if user_vec is not None:
            embs = self._cb_model.get_all_embeddings()
            if embs is not None:
                uv_norm = _align_vector(user_vec, embs.shape[1])
                uv_norm = uv_norm / (np.linalg.norm(uv_norm) + 1e-8)
                cb_raw = (embs @ uv_norm + 1.0) / 2.0
            else:
                cb_raw = np.zeros(n_items, dtype=np.float32)
        else:
            cb_raw = np.zeros(n_items, dtype=np.float32)

        combined = 0.5 * cf_scores + 0.5 * cb_raw

        # Top candidates (excluding seen)
        sorted_ids = np.argsort(combined)[::-1]
        candidates = [int(i) for i in sorted_ids if int(i) not in seen][:candidate_size]

        # Stage 2: neural re-ranking
        feats = self._build_features(user_id, cf_scores_inner, cb_raw, candidates)
        self._mlp.eval()
        with torch.no_grad():
            neural_scores = self._mlp(feats).squeeze(1).numpy()

        order = np.argsort(neural_scores)[::-1]
        results = []
        for idx in order:
            item_id = candidates[idx]
            results.append(ItemScore(item_id=item_id, score=float(neural_scores[idx])))
            if len(results) >= n:
                break
        return results
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"mlp_state_dict": self._mlp.state_dict()}, path)
        logger.info("Saved NeuralHybridModel → %s", path)

    @classmethod
    def load(cls, path: Path) -> "NeuralHybridModel":
        data = torch.load(path, map_location="cpu")
        mlp  = FusionMLP()
        mlp.load_state_dict(data["mlp_state_dict"])
        mlp.eval()
        m      = cls()
        m._mlp = mlp
        logger.info("Loaded NeuralHybridModel from %s", path)
        return m