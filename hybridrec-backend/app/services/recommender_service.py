"""
app/services/recommender_service.py
-------------------------------------
Core recommendation service — orchestrates CF + CB + Hybrid scoring.
Used by GET /recommend/{user_id} endpoint.

Loaded once at startup via app/core/startup.py.
"""

import logging
import time
from typing import Dict, List, Optional, Set

import numpy as np

from app.models.base import ItemScore

logger = logging.getLogger("hybridrec.services.recommender")

# Module-level model references — set at startup
_models: Dict = {
    "cf":              None,   # SVDModel
    "cb":              None,   # ContentBasedModel
    "hybrid_weighted": None,   # WeightedHybridModel
    "hybrid_neural":   None,   # NeuralHybridModel
    "popularity":      None,   # PopularityModel
}
_user_activity:   Optional[Dict[int, int]] = None
_item_popularity: Optional[Dict[int, int]] = None


def init(
    cf_model=None,
    cb_model=None,
    hybrid_weighted=None,
    hybrid_neural=None,
    popularity=None,
    user_activity: Optional[Dict] = None,
    item_popularity: Optional[Dict] = None,
) -> None:
    """Call once at app startup after all checkpoints are loaded."""
    global _models, _user_activity, _item_popularity
    _models["cf"]              = cf_model
    _models["cb"]              = cb_model
    _models["hybrid_weighted"] = hybrid_weighted
    _models["hybrid_neural"]   = hybrid_neural
    _models["popularity"]      = popularity
    _user_activity             = user_activity
    _item_popularity           = item_popularity

    loaded = [k for k, v in _models.items() if v is not None]
    logger.info("RecommenderService initialised — loaded: %s", loaded)


def get_recommendations(
    user_id: int,
    n: int = 10,
    strategy: str = "hybrid_neural",
    seen_items: Optional[Set[int]] = None,
) -> Dict:
    """
    Return top-N recommendations for a returning user.

    Args:
        user_id  : internal 0-indexed user index
        n        : number of recommendations
        strategy : one of hybrid_neural | hybrid_weighted | cf | cb | popularity
        seen_items : set of item indices to exclude (user's training history)

    Returns:
        dict with keys: recommendations (List[ItemScore]), strategy, latency_ms
    """
    t0   = time.time()
    seen = seen_items or set()

    model = _models.get(strategy)

    # Fallback chain: neural → weighted → cf → popularity
    if model is None:
        for fallback in ["hybrid_neural", "hybrid_weighted", "cf", "cb", "popularity"]:
            model = _models.get(fallback)
            if model is not None:
                logger.warning(
                    "Strategy '%s' not loaded — falling back to '%s'", strategy, fallback
                )
                strategy = fallback
                break

    if model is None:
        logger.error("No model available for recommendation.")
        return {"recommendations": [], "strategy": strategy, "latency_ms": 0.0}

    recs = model.recommend(user_id, n=n, seen_items=seen)

    return {
        "recommendations": recs,
        "strategy":        strategy,
        "latency_ms":      round((time.time() - t0) * 1000, 2),
    }


def get_available_strategies() -> List[str]:
    return [k for k, v in _models.items() if v is not None]


def is_strategy_loaded(strategy: str) -> bool:
    return _models.get(strategy) is not None


def is_ready() -> bool:
    return any(v is not None for v in _models.values())