"""
app/data/loader.py
------------------
Loads all processed data artifacts from data/processed/ into memory.
Called once at app startup via app/core/startup.py.
"""

import logging
import pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("hybridrec.data.loader")

IdMap = Dict[int, int]


class DataStore:
    """Holds all in-memory data artifacts after loading."""

    def __init__(self):
        self.train: Optional[pd.DataFrame] = None
        self.val:   Optional[pd.DataFrame] = None
        self.test:  Optional[pd.DataFrame] = None
        self.item_features: Optional[pd.DataFrame] = None
        self.user2idx: Optional[IdMap] = None
        self.idx2user: Optional[IdMap] = None
        self.item2idx: Optional[IdMap] = None
        self.idx2item: Optional[IdMap] = None
        self.n_users: int = 0
        self.n_items: int = 0
        self.item_feature_matrix: Optional[np.ndarray] = None

    @property
    def is_ready(self) -> bool:
        return (
            self.item_features is not None
            and self.user2idx is not None
            and self.item2idx is not None
        )


_store = DataStore()


def get_data_store() -> DataStore:
    """Returns the global DataStore singleton. Used as a FastAPI dependency."""
    return _store


def load_all(
    train_path: Path,
    val_path: Path,
    test_path: Path,
    item_features_path: Path,
    id_maps_path: Path,
) -> DataStore:
    """
    Load all processed artifacts into the global DataStore.
    Called once from app/core/startup.py.
    Gracefully skips missing files with a warning.
    """
    global _store
    _load_id_maps(id_maps_path)
    _load_item_features(item_features_path)
    _load_interactions(train_path, val_path, test_path)
    _derive_stats()

    if _store.is_ready:
        logger.info(
            "DataStore ready — %d users, %d items, item_features shape=%s",
            _store.n_users, _store.n_items,
            _store.item_features.shape if _store.item_features is not None else "N/A",
        )
    else:
        logger.warning(
            "DataStore not fully ready. Run scripts/preprocess.py to generate artifacts."
        )
    return _store


def _load_id_maps(path: Path) -> None:
    if not path.exists():
        logger.warning("id_maps.pkl not found at %s", path)
        return
    try:
        with open(path, "rb") as f:
            maps = pickle.load(f)
        _store.user2idx = maps["user2idx"]
        _store.idx2user = maps["idx2user"]
        _store.item2idx = maps["item2idx"]
        _store.idx2item = maps["idx2item"]
        logger.info("Loaded id_maps: %d users, %d items", len(_store.user2idx), len(_store.item2idx))
    except Exception as exc:
        logger.error("Failed to load id_maps: %s", exc)


def _load_item_features(path: Path) -> None:
    if not path.exists():
        logger.warning("item_features.parquet not found at %s", path)
        return
    try:
        _store.item_features = pd.read_parquet(path, engine="pyarrow")
        _store.item_feature_matrix = _store.item_features.to_numpy(dtype=np.float32)  # type: ignore
        logger.info("Loaded item_features: shape=%s", _store.item_features.shape)
    except Exception as exc:
        logger.error("Failed to load item_features: %s", exc)


def _load_interactions(train_path: Path, val_path: Path, test_path: Path) -> None:
    for name, path, attr in [
        ("train", train_path, "train"),
        ("val",   val_path,   "val"),
        ("test",  test_path,  "test"),
    ]:
        if not path.exists():
            logger.warning("%s.parquet not found at %s", name, path)
            continue
        try:
            df = pd.read_parquet(path, engine="pyarrow")
            setattr(_store, attr, df)
            logger.info("Loaded %-6s: %d rows", name, len(df))
        except Exception as exc:
            logger.error("Failed to load %s: %s", name, exc)


def _derive_stats() -> None:
    if _store.user2idx is not None:
        _store.n_users = len(_store.user2idx)
    if _store.item2idx is not None:
        _store.n_items = len(_store.item2idx)


# ── Lookup helpers ─────────────────────────────────────────────────────────────

def original_movie_id(item_idx: int) -> Optional[int]:
    if _store.idx2item is None:
        return None
    return _store.idx2item.get(item_idx)


def internal_user_id(original_user_id: int) -> Optional[int]:
    if _store.user2idx is None:
        return None
    return _store.user2idx.get(original_user_id)


def internal_item_id(original_movie_id: int) -> Optional[int]:
    if _store.item2idx is None:
        return None
    return _store.item2idx.get(original_movie_id)


def get_item_feature_vector(item_idx: int) -> Optional[np.ndarray]:
    if _store.item_feature_matrix is None:
        return None
    if item_idx < 0 or item_idx >= len(_store.item_feature_matrix):
        return None
    return _store.item_feature_matrix[item_idx]


def get_all_item_features() -> Optional[np.ndarray]:
    return _store.item_feature_matrix