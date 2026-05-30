"""app/schemas/movie.py"""

from typing import List, Optional
from pydantic import BaseModel


class Movie(BaseModel):
    movie_id: int
    title: str
    genres: List[str]
    release_year: Optional[int] = None


class MovieDetail(Movie):
    avg_rating: Optional[float] = None
    n_ratings: Optional[int] = None
    top_tags: Optional[List[str]] = None


