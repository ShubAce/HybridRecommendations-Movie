"""app/api/v1/cold_start.py — POST /recommend/cold-start, GET /recommend/cold-start/questions"""

import time

from fastapi import APIRouter, HTTPException, status

from app.schemas.cold_start import ColdStartRequest, ColdStartResponse, QuizQuestion
from app.schemas.recommend import ItemScore as SchemaItemScore
from app.services import cold_start_service
from app.data import movie_store
from app.core.startup import get_state

router = APIRouter()


@router.get("/cold-start/questions")
def get_questions():
    """Returns the 5 pairwise preference quiz questions."""
    questions = cold_start_service.get_quiz_questions()
    return {"questions": questions, "total": len(questions)}


@router.post("/cold-start", response_model=ColdStartResponse)
def recommend_cold_start(body: ColdStartRequest):
    """
    Accepts 5 quiz answers and returns personalised recommendations
    for a brand-new user with no interaction history.
    """
    t0 = time.time()

    if not cold_start_service.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Cold start model not loaded. Run training/train_cold_start.py first.",
        )

    result = cold_start_service.recommend_for_new_user(
        answers=body.preferences,
        n=body.n,
    )

    recs = result["recommendations"]
    state   = get_state()
    id_maps = state.get("id_maps")
    idx2item = id_maps["idx2item"] if id_maps else {}

    enriched = []
    for r in recs:
        orig_id = idx2item.get(r.item_id)
        meta    = movie_store.get_by_id(orig_id) if orig_id else None
        enriched.append(SchemaItemScore(
            movie_id        = r.item_id,
            original_id     = orig_id,
            title           = meta["title"]  if meta else f"Movie {r.item_id}",
            genres          = meta["genres"] if meta else [],
            release_year    = meta["release_year"] if meta else None,
            predicted_score = round(r.score, 4),
        ))

    return ColdStartResponse(
        recommendations     = enriched,
        pseudo_vector_norm  = result.get("pseudo_vector_norm"),
        fallback            = result.get("fallback", False),
        latency_ms          = round((time.time() - t0) * 1000, 2),
    )