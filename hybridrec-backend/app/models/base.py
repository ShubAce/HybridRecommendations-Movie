"""
app/models/base.py
------------------
Abstract base class that all recommender models must implement.
Enforces a consistent interface across CF, content-based, hybrid, and cold-start models.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Set


@dataclass
class ItemScore:
    """A single recommendation result."""
    item_id: int       # internal 0-indexed item ID
    score: float       # higher = more relevant (normalised to [0, 1])


class BaseRecommender(ABC):
    """
    Every recommender model implements these two methods.
    All IDs are internal (0-indexed) — conversion to original MovieLens IDs
    is done in the service layer.
    """

    @abstractmethod
    def recommend(self, user_id: int, n: int = 10,
                  seen_items: Optional[Set[int]] = None) -> List[ItemScore]:
        """
        Return the top-n recommended items for a given user.

        Args:
            user_id: Internal (remapped) user index.
            n: Number of items to return.
            seen_items: Set of item IDs to exclude (already interacted with).

        Returns:
            List of ItemScore, sorted descending by score.
        """
        ...

    @abstractmethod
    def score(self, user_id: int, item_id: int) -> float:
        """
        Return the predicted relevance score for a single (user, item) pair.

        Args:
            user_id: Internal user index.
            item_id: Internal item index.

        Returns:
            Float score in [0, 1].
        """
        ...