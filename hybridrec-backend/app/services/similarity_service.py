"""
app/services/similarity_service.py
------------------------------------
Item-to-item similarity lookup service.
Uses pre-computed embeddings from ContentBasedModel.

Loaded once at startup; used by GET /similar/{movie_id}.
"""

import logging
from typing import List, Optional

import numpy as np

from app.models.base import ItemScore

logger = logging.getLogger("hybridrec.services.similarity")

# Module-level reference — populated at startup
_cb_model = None


def init(cb_model) -> None:
    """Call at startup once ContentBasedModel is loaded."""
    global _cb_model
    _cb_model = cb_model
    logger.info(
        "SimilarityService initialised — %d items, embed_dim=%d",
        cb_model.n_items, cb_model.embed_dim,
    )


def get_similar(
    item_idx: int,
    n: int = 10,
    exclude_self: bool = True,
) -> List[ItemScore]:
    """
    Return the n most similar items to item_idx by cosine similarity.

    Args:
        item_idx     : internal 0-indexed item index
        n            : number of results
        exclude_self : exclude the query item

    Returns:
        List[ItemScore] sorted descending by similarity.
        Empty list if model not loaded or item_idx out of range.
    """
    if _cb_model is None:
        logger.warning("SimilarityService: ContentBasedModel not loaded.")
        return []
    return _cb_model.get_similar(item_idx, n=n, exclude_self=exclude_self)


def get_embedding(item_idx: int) -> Optional[np.ndarray]:
    """Return the 128-d embedding for a single item."""
    if _cb_model is None:
        return None
    return _cb_model.get_embedding(item_idx)


def get_all_embeddings() -> Optional[np.ndarray]:
    """Return the full (n_items × 128) embedding matrix."""
    if _cb_model is None:
        return None
    return _cb_model.get_all_embeddings()


def score_items_for_user_vector(
    user_vector: np.ndarray,
    seen_items: Optional[set] = None,
    n: int = 10,
) -> List[ItemScore]:
    """
    Score all items by cosine similarity to a user latent vector.
    Used by the hybrid fusion layer (Phase 4).
    """
    if _cb_model is None:
        return []
    return _cb_model.score_items_for_user_vector(
        user_vector, seen_items=seen_items, n=n
    )