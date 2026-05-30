"""app/api/v1/similar.py — GET /similar/{movie_id}"""

import time
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, status

from app.core.startup import get_state
from app.data import movie_store
from app.schemas.recommend import ItemScore as SchemaItemScore
from app.services import similarity_service

router = APIRouter()


@router.get("/{movie_id}")
def get_similar_movies(
    movie_id: int,
    n: int = Query(default=10, ge=1, le=50),
    use_original_id: bool = Query(
        default=False,
        description="If True, movie_id is treated as original MovieLens ID. "
                    "If False, it is treated as internal 0-indexed item index.",
    ),
):
    """Returns n most similar movies by content embedding cosine similarity."""
    t0 = time.time()

    state    = get_state()
    id_maps  = state.get("id_maps")

    if state.get("cb_model") is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Similarity service not loaded.",
        )

    # Resolve to internal item idx
    item_idx = movie_id
    if use_original_id and id_maps:
        item_idx = id_maps["item2idx"].get(movie_id)
        if item_idx is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Movie with original ID {movie_id} not found in dataset.",
            )

    similar = similarity_service.get_similar(item_idx, n=n)

    if not similar:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Similarity service not loaded.",
        )

    idx2item = id_maps["idx2item"] if id_maps else {}
    results  = []
    for s in similar:
        orig_id = idx2item.get(s.item_id)
        meta    = movie_store.get_by_id(orig_id) if orig_id else None
        results.append(SchemaItemScore(
            movie_id        = s.item_id,
            original_id     = orig_id,
            title           = meta["title"]  if meta else f"Movie {s.item_id}",
            genres          = meta["genres"] if meta else [],
            release_year    = meta["release_year"] if meta else None,
            predicted_score = round(s.score, 4),
        ))

    return {
        "query_movie_id": movie_id,
        "similar":        results,
        "latency_ms":     round((time.time() - t0) * 1000, 2),
    }