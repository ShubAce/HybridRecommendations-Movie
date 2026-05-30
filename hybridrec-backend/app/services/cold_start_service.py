"""
app/services/cold_start_service.py
------------------------------------
Cold start service — quiz questions to recommendations pipeline.
Used by POST /recommend/cold-start endpoint.
"""

import logging
import time
from typing import Dict, List, Optional

import numpy as np

from app.models.cold_start import QUIZ_QUESTIONS, ColdStartModel
from app.models.base import ItemScore

logger = logging.getLogger("hybridrec.services.cold_start")

_cs_model  = None
_cb_model  = None
_pop_model = None


def init(cs_model: ColdStartModel, cb_model, pop_model=None) -> None:
    global _cs_model, _cb_model, _pop_model
    _cs_model  = cs_model
    _cb_model  = cb_model
    _pop_model = pop_model
    logger.info("ColdStartService initialised.")


def get_quiz_questions() -> List[Dict]:
    return QUIZ_QUESTIONS


def recommend_for_new_user(
    answers: List[float],
    n: int = 10,
    seen_items: Optional[set] = None,
) -> Dict:
    """
    Full pipeline: 5 quiz answers -> pseudo user vector -> top-N recs.

    Args:
        answers    : List[float] of length 5, values in {0.0, 0.5, 1.0}
        n          : number of recommendations
        seen_items : items to exclude

    Returns:
        dict with recommendations, pseudo_vector_norm, latency_ms
    """
    t0   = time.time()
    seen = seen_items or set()

    if _cs_model is None or _cb_model is None:
        logger.warning("ColdStartService not initialised — falling back to popularity.")
        if _pop_model is not None:
            recs = _pop_model.recommend(user_id=0, n=n, seen_items=seen)
            return {
                "recommendations":    recs,
                "pseudo_vector_norm": None,
                "fallback":           True,
                "latency_ms":         round((time.time() - t0) * 1000, 2),
            }
        return {
            "recommendations":    [],
            "pseudo_vector_norm": None,
            "fallback":           True,
            "latency_ms":         0.0,
        }

    pseudo_vec = _cs_model.answers_to_vector(answers)
    vec_norm   = float(np.linalg.norm(pseudo_vec))
    recs       = _cb_model.score_items_for_user_vector(pseudo_vec, seen_items=seen, n=n)

    return {
        "recommendations":    recs,
        "pseudo_vector_norm": vec_norm,
        "fallback":           False,
        "latency_ms":         round((time.time() - t0) * 1000, 2),
    }


def is_ready() -> bool:
    return _cs_model is not None and _cb_model is not None