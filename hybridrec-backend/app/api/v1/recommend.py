"""app/api/v1/recommend.py — GET /recommend/{user_id}"""

import time
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.deps import get_app_state
from app.core.config import settings
from app.data import movie_store, user_store
from app.schemas.recommend import RecommendResponse, ItemScore as SchemaItemScore
from app.services import recommender_service

router = APIRouter()


@router.get("/{user_id}", response_model=RecommendResponse)
def recommend_for_user(
    user_id: int,
    n: int = Query(default=10, ge=1, le=100),
    strategy: Literal[
        "hybrid_neural",
        "hybrid_weighted",
        "cf_only",
        "content_only",
        "popularity",
    ] = Query(
        default="hybrid_neural",
    ),
    state: dict = Depends(get_app_state),
):
    """Returns top-N personalised recommendations for a returning user."""
    t0 = time.time()

    if not recommender_service.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recommender models not loaded.",
        )

    # Map strategy aliases
    strategy_map = {
        "cf_only":      "cf",
        "content_only": "cb",
    }
    internal_strategy = strategy_map.get(strategy, strategy)

    if not recommender_service.is_strategy_loaded(internal_strategy):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Strategy '{strategy}' not loaded.",
        )

    cache = state.get("rec_cache") if state else None
    cache_key = (user_id, n, strategy)
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            return RecommendResponse(
                user_id          = user_id,
                n_interactions   = user_store.n_interactions(user_id),
                strategy         = strategy,
                recommendations  = cached,
                latency_ms       = round((time.time() - t0) * 1000, 2),
            )

    # Get seen items from training history
    id_maps   = state.get("id_maps")
    seen_items = set()
    if id_maps:
        seen_items = user_store.get_rated_items(user_id)

    result = recommender_service.get_recommendations(
        user_id=user_id,
        n=n,
        strategy=internal_strategy,
        seen_items=seen_items,
    )

    recs = result["recommendations"]

    # Enrich with movie metadata
    idx2item = id_maps["idx2item"] if id_maps else {}
    enriched = []
    for r in recs:
        orig_id = idx2item.get(r.item_id)
        meta    = movie_store.get_by_id(orig_id) if orig_id else None
        enriched.append(SchemaItemScore(
            movie_id        = r.item_id,
            original_id     = orig_id,
            title           = meta["title"]   if meta else f"Movie {r.item_id}",
            genres          = meta["genres"]  if meta else [],
            release_year    = meta["release_year"] if meta else None,
            predicted_score = round(r.score, 4),
        ))

    if cache is not None:
        if len(cache) >= settings.cache_max_users:
            cache.clear()
        cache[cache_key] = enriched

    return RecommendResponse(
        user_id          = user_id,
        n_interactions   = user_store.n_interactions(user_id),
        strategy         = strategy,
        recommendations  = enriched,
        latency_ms       = round((time.time() - t0) * 1000, 2),
    )