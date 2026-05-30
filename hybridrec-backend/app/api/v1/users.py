"""app/api/v1/users.py — GET /users/{user_id}/history"""

from fastapi import APIRouter, HTTPException, Query, status
from app.data import user_store
from app.core.startup import get_state
from app.data import movie_store

router = APIRouter()


@router.get("/{user_id}/history")
def get_user_history(
    user_id: int,
    limit: int = Query(default=20, ge=1, le=200),
):
    """Returns the most recent interactions for a user."""
    if not user_store.user_exists(user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User {user_id} not found in training data.",
        )
    history  = user_store.get_history(user_id, limit=limit)
    state    = get_state()
    id_maps  = state.get("id_maps") or {}
    idx2item = id_maps.get("idx2item", {})

    enriched = []
    for h in history:
        orig_id = idx2item.get(h["item_idx"])
        meta    = movie_store.get_by_id(orig_id) if orig_id else None
        enriched.append({
            "item_idx":   int(h["item_idx"]),
            "original_id": int(orig_id) if orig_id is not None else None,
            "title":      meta["title"]  if meta else f"Movie {h['item_idx']}",
            "genres":     meta["genres"] if meta else [],
            "rating":     float(h["rating"]),
        })

    return {
        "user_id":      user_id,
        "n_total":      user_store.n_interactions(user_id),
        "history":      enriched,
    }