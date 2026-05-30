"""app/schemas/cold_start.py"""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator
from app.schemas.recommend import ItemScore


class QuizQuestion(BaseModel):
    id:        int
    movie_a:   dict
    movie_b:   dict
    dimension: str


class ColdStartRequest(BaseModel):
    preferences: List[float] = Field(..., min_length=5, max_length=5)
    n:           int          = Field(default=10, ge=1, le=100)

    @field_validator("preferences")
    @classmethod
    def validate_range(cls, v):
        for val in v:
            if val not in (0.0, 0.5, 1.0):
                raise ValueError("Each preference must be 0.0, 0.5, or 1.0")
        return v


class ColdStartResponse(BaseModel):
    recommendations:    List[ItemScore]
    pseudo_vector_norm: Optional[float] = None
    fallback:           bool            = False
    latency_ms:         float