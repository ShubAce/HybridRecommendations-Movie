"""
app/models/collaborative.py
----------------------------
SVD and ALS collaborative filtering models.
Both implement the BaseRecommender interface.

SVDModel  — wraps scikit-surprise SVD (explicit rating prediction)
ALSModel  — wraps implicit ALS (implicit feedback / BPR-style)
PopularityModel — global popularity baseline (no personalisation)
"""

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from app.models.base import BaseRecommender, ItemScore

logger = logging.getLogger("hybridrec.models.collaborative")


# ── Popularity Baseline ────────────────────────────────────────────────────────

class PopularityModel(BaseRecommender):
    """
    Non-personalised baseline: recommends the globally most-rated items
    that the user has not already seen.

    Useful as a lower-bound benchmark and cold-start fallback.
    """

    def __init__(self):
        self._popular_items: List[int] = []   # item indices sorted by popularity desc
        self._is_fitted = False

    def fit(self, train: pd.DataFrame) -> "PopularityModel":
        """
        Build popularity ranking from training interactions.

        Args:
            train: DataFrame with columns [userId, movieId, rating, label]
                   where userId/movieId are already 0-indexed.
        """
        pos = train[train["label"] == 1] if "label" in train.columns else train
        counts = pos.groupby("movieId").size().sort_values(ascending=False)
        self._popular_items = counts.index.tolist()
        self._is_fitted = True
        logger.info("PopularityModel fitted on %d items", len(self._popular_items))
        return self

    def recommend(self, user_id: int, n: int = 10,
                  seen_items: Optional[set] = None) -> List[ItemScore]:
        if not self._is_fitted:
            raise RuntimeError("Call fit() before recommend()")
        seen = seen_items or set()
        results, rank = [], 0
        for item_id in self._popular_items:
            if item_id in seen:
                continue
            # Score = normalised rank (1.0 for most popular, decreasing)
            score = 1.0 - (rank / max(len(self._popular_items), 1))
            results.append(ItemScore(item_id=item_id, score=float(score)))
            rank += 1
            if len(results) >= n:
                break
        return results

    def score(self, user_id: int, item_id: int) -> float:
        if not self._is_fitted or item_id not in self._popular_items:
            return 0.0
        rank = self._popular_items.index(item_id)
        return 1.0 - (rank / len(self._popular_items))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"popular_items": self._popular_items}, f,
                        protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved PopularityModel → %s", path)

    @classmethod
    def load(cls, path: Path) -> "PopularityModel":
        with open(path, "rb") as f:
            data = pickle.load(f)
        m = cls()
        m._popular_items = data["popular_items"]
        m._is_fitted = True
        return m


# ── SVD Model ─────────────────────────────────────────────────────────────────

class SVDModel(BaseRecommender):
    """
    Explicit rating prediction via SVD (scikit-surprise).

    Training: minimises RMSE on observed (user, item, rating) triples.
    Inference: scores all unseen items by predicted rating; returns top-N.

    User/item vectors are extracted from Surprise internals and cached as
    numpy arrays for fast batch scoring at inference time.
    """

    def __init__(self, n_factors: int = 128, n_epochs: int = 20,
                 lr_all: float = 0.005, reg_all: float = 0.02):
        self.n_factors = n_factors
        self.n_epochs  = n_epochs
        self.lr_all    = lr_all
        self.reg_all   = reg_all

        self._algo           = None      # surprise SVD instance
        self._user_factors: Optional[np.ndarray] = None      # np.ndarray (n_users × n_factors)
        self._item_factors: Optional[np.ndarray] = None      # np.ndarray (n_items × n_factors)
        self._user_biases: Optional[np.ndarray]  = None      # np.ndarray (n_users,)
        self._item_biases: Optional[np.ndarray]  = None      # np.ndarray (n_items,)
        self._global_mean    = 0.0
        self._trainset       = None      # surprise Trainset (for inner-id mapping)
        self._backend: Optional[str]         = None      # "surprise" or "numpy"
        self._user_ids: Optional[List[int]]  = None      # raw user IDs in inner-id order
        self._item_ids: Optional[List[int]]  = None      # raw item IDs in inner-id order
        self._user_index: Optional[Dict[int, int]] = None  # raw user ID -> inner id
        self._item_index: Optional[Dict[int, int]] = None  # raw item ID -> inner id
        self._is_fitted      = False
        self.n_users         = 0
        self.n_items         = 0

    def fit(self, train: pd.DataFrame) -> "SVDModel":
        """
        Fit SVD on the training interactions.

        Args:
            train: DataFrame with [userId, movieId, rating, label] (0-indexed IDs).
                   Only positive interactions (label==1) are used.
        """
        try:
            return self._fit_with_surprise(train)
        except Exception as exc:
            logger.warning(
                "Falling back to NumPy SVD backend because Surprise could not be used: %s",
                exc,
            )
            return self._fit_with_numpy(train)

    def _prepare_positive_interactions(self, train: pd.DataFrame) -> pd.DataFrame:
        pos = train[train["label"] == 1].copy() if "label" in train.columns else train.copy()
        return pos[["userId", "movieId", "rating"]].rename(
            columns={"userId": "user", "movieId": "item"}
        )

    def _set_index_maps(self, pos: pd.DataFrame) -> None:
        user_ids = sorted(pos["user"].astype(int).unique().tolist())
        item_ids = sorted(pos["item"].astype(int).unique().tolist())
        self._user_ids = user_ids
        self._item_ids = item_ids
        self._user_index = {user_id: idx for idx, user_id in enumerate(user_ids)}
        self._item_index = {item_id: idx for idx, item_id in enumerate(item_ids)}
        self.n_users = len(user_ids)
        self.n_items = len(item_ids)

    def _fit_with_surprise(self, train: pd.DataFrame) -> "SVDModel":
        from surprise import SVD, Dataset, Reader

        logger.info(
            "Fitting SVD — n_factors=%d, n_epochs=%d, lr=%.4f, reg=%.3f",
            self.n_factors, self.n_epochs, self.lr_all, self.reg_all,
        )

        pos = self._prepare_positive_interactions(train)
        self._set_index_maps(pos)

        # surprise expects string IDs
        pos["user"] = pos["user"].astype(str)
        pos["item"] = pos["item"].astype(str)

        reader = Reader(rating_scale=(0.5, 5.0))
        dataset = Dataset.load_from_df(pos, reader)
        trainset = dataset.build_full_trainset()

        algo = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            verbose=False,
        )
        algo.fit(trainset)

        self._algo = algo
        self._trainset = trainset
        self._backend = "surprise"
        self._global_mean = trainset.global_mean

        self._user_factors = algo.pu
        self._item_factors = algo.qi
        self._user_biases = algo.bu
        self._item_biases = algo.bi
        self._is_fitted = True

        logger.info(
            "SVD fitted: %d users, %d items, %d factors",
            self.n_users, self.n_items, self.n_factors,
        )
        return self

    def _fit_with_numpy(self, train: pd.DataFrame) -> "SVDModel":
        logger.info("Fitting NumPy fallback bias model — n_factors=%d", self.n_factors)

        pos = self._prepare_positive_interactions(train)
        if pos.empty:
            raise ValueError("SVDModel.fit requires at least one positive interaction")

        self._set_index_maps(pos)
        assert self._user_index is not None and self._item_index is not None, (
            "_set_index_maps must populate _user_index and _item_index"
        )
        assert self._user_biases is not None and self._item_biases is not None, (
            "biases must be populated"
        )

        ratings = pos["rating"].astype(float)
        self._global_mean = float(ratings.mean())

        # Dense SVD is infeasible on the full MovieLens matrix in this environment.
        # Use a sparse-friendly bias model as the fallback backend.
        user_means = pos.groupby("user")["rating"].mean()
        item_means = pos.groupby("item")["rating"].mean()

        self._user_factors = np.zeros((self.n_users, self.n_factors), dtype=np.float64)
        self._item_factors = np.zeros((self.n_items, self.n_factors), dtype=np.float64)
        self._user_biases = np.zeros(self.n_users, dtype=np.float64)
        self._item_biases = np.zeros(self.n_items, dtype=np.float64)

        for raw_user_id, mean_rating in user_means.items():
            inner_uid = self._user_index.get(int(str(raw_user_id)))
            if inner_uid is not None:
                self._user_biases[inner_uid] = float(mean_rating) - self._global_mean

        for raw_item_id, mean_rating in item_means.items():
            inner_iid = self._item_index.get(int(str(raw_item_id)))
            if inner_iid is not None:
                self._item_biases[inner_iid] = float(mean_rating) - self._global_mean

        self._algo = None
        self._trainset = None
        self._backend = "numpy"
        self._is_fitted = True

        logger.info(
            "NumPy SVD fitted: %d users, %d items, %d factors",
            self.n_users, self.n_items, self.n_factors,
        )
        return self

    def _inner_uid(self, user_id: int) -> Optional[int]:
        """Convert external 0-indexed user_id → surprise inner id."""
        if self._backend == "surprise" and self._trainset is not None:
            try:
                return self._trainset.to_inner_uid(str(user_id))
            except ValueError:
                return None
        if self._user_index is None:
            return None
        return self._user_index.get(int(user_id))

    def _inner_iid(self, item_id: int) -> Optional[int]:
        """Convert external 0-indexed item_id → inner id."""
        if self._backend == "surprise" and self._trainset is not None:
            try:
                return self._trainset.to_inner_iid(str(item_id))
            except ValueError:
                return None
        if self._item_index is None:
            return None
        return self._item_index.get(int(item_id))

    def _raw_item_id(self, inner_iid: int) -> Optional[int]:
        if self._backend == "surprise" and self._trainset is not None:
            try:
                return int(self._trainset.to_raw_iid(inner_iid))
            except (ValueError, IndexError):
                return None
        if self._item_ids is None or inner_iid < 0 or inner_iid >= len(self._item_ids):
            return None
        return int(self._item_ids[inner_iid])

    def score(self, user_id: int, item_id: int) -> float:
        if not self._is_fitted:
            raise RuntimeError("Call fit() before score()")
        iuid = self._inner_uid(user_id)
        iiid = self._inner_iid(item_id)
        if iuid is None or iiid is None:
            return self._global_mean / 5.0   # fallback: normalised global mean

        assert self._user_biases is not None and self._item_biases is not None
        assert self._user_factors is not None and self._item_factors is not None

        pred = (
            self._global_mean
            + self._user_biases[iuid]
            + self._item_biases[iiid]
            + np.dot(self._user_factors[iuid], self._item_factors[iiid])
        )
        # Clip to [0.5, 5.0] and normalise to [0, 1]
        return float(np.clip((pred - 0.5) / 4.5, 0.0, 1.0))

    def score_all_items(self, user_id: int) -> np.ndarray:
        """
        Vectorised: return predicted scores for ALL items for one user.
        Returns array of shape (n_items_in_trainset,) in inner-id order.
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before score_all_items()")

        assert self._user_biases is not None and self._item_biases is not None
        assert self._user_factors is not None and self._item_factors is not None

        n_items_actual = len(self._item_factors)
        iuid = self._inner_uid(user_id)
        if iuid is None:
            # Unknown user: return normalised global mean for every item
            return np.full(n_items_actual, self._global_mean / 5.0)

        assert self._user_biases is not None and self._item_biases is not None
        assert self._user_factors is not None and self._item_factors is not None

        # Broadcasting: (n_items × n_factors) @ (n_factors,) = (n_items,)
        scores = (
            self._global_mean
            + self._user_biases[iuid]
            + self._item_biases
            + self._item_factors @ self._user_factors[iuid]
        )
        return np.clip((scores - 0.5) / 4.5, 0.0, 1.0)

    def recommend(self, user_id: int, n: int = 10,
                  seen_items: Optional[set] = None) -> List[ItemScore]:
        if not self._is_fitted:
            raise RuntimeError("Call fit() before recommend()")

        all_scores = self.score_all_items(user_id)  # (n_items,) in inner-id order

        # Map inner ids → external ids and filter seen items
        seen = seen_items or set()
        results = []
        for inner_iid in np.argsort(all_scores)[::-1]:
            ext_iid = self._raw_item_id(int(inner_iid))
            if ext_iid is None:
                continue
            if ext_iid in seen:
                continue
            results.append(ItemScore(item_id=ext_iid, score=float(all_scores[inner_iid])))
            if len(results) >= n:
                break
        return results

    def get_user_vector(self, user_id: int) -> Optional[np.ndarray]:
        """Return the latent factor vector for a user (used by cold start in Phase 5)."""
        iuid = self._inner_uid(user_id)
        if iuid is None or self._user_factors is None:
            return None
        return self._user_factors[iuid].copy()

    def get_all_user_vectors(self) -> np.ndarray:
        """Return full user factor matrix (n_users × n_factors)."""
        assert self._user_factors is not None
        return self._user_factors.copy()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "backend":      self._backend,
                "algo":         self._algo,
                "trainset":     self._trainset,
                "user_ids":     self._user_ids,
                "item_ids":     self._item_ids,
                "n_factors":    self.n_factors,
                "n_epochs":     self.n_epochs,
                "lr_all":       self.lr_all,
                "reg_all":      self.reg_all,
                "global_mean":  self._global_mean,
                "user_factors": self._user_factors,
                "item_factors": self._item_factors,
                "user_biases":  self._user_biases,
                "item_biases":  self._item_biases,
                "n_users":      self.n_users,
                "n_items":      self.n_items,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved SVDModel → %s", path)

    @classmethod
    def load(cls, path: Path) -> "SVDModel":
        with open(path, "rb") as f:
            data = pickle.load(f)
        m = cls(
            n_factors=data["n_factors"],
            n_epochs=data["n_epochs"],
            lr_all=data["lr_all"],
            reg_all=data["reg_all"],
        )
        m._backend       = data.get("backend")
        m._algo          = data["algo"]
        m._trainset      = data["trainset"]
        m._user_ids      = data.get("user_ids")
        m._item_ids      = data.get("item_ids")
        m._user_index    = {int(u): idx for idx, u in enumerate(m._user_ids or [])}
        m._item_index    = {int(i): idx for idx, i in enumerate(m._item_ids or [])}
        m._global_mean   = data["global_mean"]
        m._user_factors  = data["user_factors"] if data.get("user_factors") is not None else data["algo"].pu
        m._item_factors  = data["item_factors"] if data.get("item_factors") is not None else data["algo"].qi
        m._user_biases   = data["user_biases"] if data.get("user_biases") is not None else data["algo"].bu
        m._item_biases   = data["item_biases"] if data.get("item_biases") is not None else data["algo"].bi
        m._is_fitted     = True
        m.n_users        = data["n_users"]
        m.n_items        = data["n_items"]
        logger.info("Loaded SVDModel from %s", path)
        return m


# ── ALS Model ─────────────────────────────────────────────────────────────────

class ALSModel(BaseRecommender):
    """
    Implicit ALS (Alternating Least Squares) via the `implicit` library.

    Treats ratings as confidence scores (higher rating = higher confidence)
    rather than explicit preferences. Better for implicit feedback scenarios.

    Reference: Hu, Koren, Volinsky (2008) — Collaborative Filtering for
    Implicit Feedback Datasets.
    """

    def __init__(self, factors: int = 128, regularization: float = 0.01,
                 iterations: int = 50, alpha: float = 40.0):
        self.factors        = factors
        self.regularization = regularization
        self.iterations     = iterations
        self.alpha          = alpha   # confidence scaling: c_ui = 1 + alpha * r_ui

        self._model       = None
        self._user_matrix: Optional[np.ndarray] = None   # (n_users × factors) numpy array
        self._item_matrix: Optional[np.ndarray] = None   # (n_items × factors) numpy array
        self._is_fitted   = False
        self.n_users      = 0
        self.n_items      = 0

    def fit(self, train: pd.DataFrame, n_users: int, n_items: int) -> "ALSModel":
        """
        Fit ALS on the training interactions.

        Args:
            train   : DataFrame with [userId, movieId, rating, label] (0-indexed).
            n_users : Total number of users (from id_maps).
            n_items : Total number of items (from id_maps).
        """
        try:
            import implicit
            from implicit.als import AlternatingLeastSquares
        except ImportError:
            raise ImportError("implicit not installed. Run: pip install implicit")
        try:
            from scipy.sparse import csr_matrix
        except ImportError:
            raise ImportError("scipy not installed.")

        logger.info(
            "Fitting ALS — factors=%d, reg=%.3f, iterations=%d, alpha=%.1f",
            self.factors, self.regularization, self.iterations, self.alpha,
        )

        pos = train[train["label"] == 1].copy() if "label" in train.columns else train.copy()

        # Build user-item confidence matrix  C = 1 + alpha * r
        # Implicit >= 0.6.0 expects user-item CSR matrix, shape (n_users, n_items)
        confidence = 1.0 + self.alpha * pos["rating"].to_numpy(dtype=float)
        rows = pos["userId"].values.astype(np.int32)    # user indices
        cols = pos["movieId"].values.astype(np.int32)   # item indices

        user_item_matrix = csr_matrix(
            (confidence, (rows, cols)),
            shape=(n_users, n_items),
            dtype=np.float32,
        )

        self.n_users = n_users
        self.n_items = n_items

        model = AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            calculate_training_loss=True,
        )
        model.fit(user_item_matrix, show_progress=True)

        self._model       = model
        self._user_matrix = np.array(model.user_factors)   # (n_users × factors)
        self._item_matrix = np.array(model.item_factors)   # (n_items × factors)
        self._is_fitted   = True

        logger.info(
            "ALS fitted: %d users, %d items, %d factors",
            self.n_users, self.n_items, self.factors,
        )
        return self

    def score(self, user_id: int, item_id: int) -> float:
        if not self._is_fitted or self._user_matrix is None or self._item_matrix is None:
            raise RuntimeError("Call fit() before score()")
        if user_id < 0 or user_id >= self.n_users:
            return 0.0
        if item_id < 0 or item_id >= self.n_items:
            return 0.0
        raw = float(np.dot(self._user_matrix[user_id], self._item_matrix[item_id]))
        return float(1.0 / (1.0 + np.exp(-raw)))

    def score_all_items(self, user_id: int) -> np.ndarray:
        """Vectorised: dot product of user vector with all item vectors → (n_items,)."""
        if not self._is_fitted or self._user_matrix is None or self._item_matrix is None:
            raise RuntimeError("Call fit() before score_all_items()")
        if user_id < 0 or user_id >= self.n_users:
            return np.zeros(self.n_items, dtype=np.float32)
        raw = self._item_matrix @ self._user_matrix[user_id]    # (n_items,)
        # Sigmoid to map raw dot-product scores → (0, 1)
        return (1.0 / (1.0 + np.exp(-raw))).astype(np.float32)

    def recommend(self, user_id: int, n: int = 10,
                  seen_items: Optional[set] = None) -> List[ItemScore]:
        if not self._is_fitted:
            raise RuntimeError("Call fit() before recommend()")
        all_scores = self.score_all_items(user_id)
        seen = seen_items or set()

        top_indices = np.argsort(all_scores)[::-1]
        results = []
        for item_id in top_indices:
            if int(item_id) in seen:
                continue
            results.append(ItemScore(item_id=int(item_id), score=float(all_scores[item_id])))
            if len(results) >= n:
                break
        return results

    def get_user_vector(self, user_id: int) -> Optional[np.ndarray]:
        if not self._is_fitted or user_id < 0 or user_id >= self.n_users or self._user_matrix is None:
            return None
        return self._user_matrix[user_id].copy()

    def get_all_user_vectors(self) -> np.ndarray:
        assert self._user_matrix is not None
        return self._user_matrix.copy()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "model":          self._model,
                "user_matrix":    self._user_matrix,
                "item_matrix":    self._item_matrix,
                "factors":        self.factors,
                "regularization": self.regularization,
                "iterations":     self.iterations,
                "alpha":          self.alpha,
                "n_users":        self.n_users,
                "n_items":        self.n_items,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved ALSModel → %s", path)

    @classmethod
    def load(cls, path: Path) -> "ALSModel":
        with open(path, "rb") as f:
            data = pickle.load(f)
        m = cls(
            factors=data["factors"],
            regularization=data["regularization"],
            iterations=data["iterations"],
            alpha=data["alpha"],
        )
        m._model       = data["model"]
        m._user_matrix = data["user_matrix"]
        m._item_matrix = data["item_matrix"]
        m._is_fitted   = True
        m.n_users      = data["n_users"]
        m.n_items      = data["n_items"]
        logger.info("Loaded ALSModel from %s", path)
        return m