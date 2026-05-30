"""
app/data/user_store.py
----------------------
User interaction history lookup.
Builds a per-user rating history index from the train split at startup.
"""

import logging
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger("hybridrec.data.user_store")

# {internal_user_idx → list of (internal_item_idx, rating, timestamp)}
_user_history: Dict[int, List[dict]] = {}


def build_user_index(train: pd.DataFrame) -> None:
    """
    Build the user history index from the train DataFrame.
    Call once at startup after loader.load_all().

    Args:
        train: DataFrame with columns [userId, movieId, rating, timestamp, label]
               where userId and movieId are already remapped to 0-indexed.
    """
    global _user_history
    if train is None or len(train) == 0:
        logger.warning("train DataFrame is empty — user history index not built.")
        return

    pos = train[train.get("label", pd.Series(1, index=train.index)) == 1]
    grouped = pos.groupby("userId")

    _user_history = {}
    for uid, group in grouped:
        _user_history[int(uid)] = [
            {
                "item_idx":  int(row["movieId"]),
                "rating":    float(row["rating"]),
                "timestamp": float(row["timestamp"]),
            }
            for _, row in group.iterrows()
        ]

    logger.info("Built user history index for %d users", len(_user_history))


def get_history(user_idx: int, limit: int = 50) -> List[dict]:
    """Return the most recent `limit` interactions for a user (by timestamp)."""
    history = _user_history.get(user_idx, [])
    return sorted(history, key=lambda x: x["timestamp"], reverse=True)[:limit]


def get_rated_items(user_idx: int) -> set:
    """Return the set of item indices rated by a user (for negative filtering)."""
    return {h["item_idx"] for h in _user_history.get(user_idx, [])}


def n_interactions(user_idx: int) -> int:
    return len(_user_history.get(user_idx, []))


def user_exists(user_idx: int) -> bool:
    return user_idx in _user_history