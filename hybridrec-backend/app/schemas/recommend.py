"""app/schemas/recommend.py"""

from typing import List, Optional
from pydantic import BaseModel, Field


class ItemScore(BaseModel):
    movie_id:        int
    original_id:     Optional[int]   = None
    title:           str             = ""
    genres:          List[str]       = []
    release_year:    Optional[int]   = None
    predicted_score: float           = Field(..., ge=0.0, le=1.0)


class RecommendResponse(BaseModel):
    user_id:         int
    n_interactions:  Optional[int]   = None
    strategy:        str
    recommendations: List[ItemScore]
    latency_ms:      float