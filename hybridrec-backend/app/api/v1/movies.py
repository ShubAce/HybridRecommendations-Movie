"""app/api/v1/movies.py — GET /movies, GET /movies/{movie_id}"""

from typing import Optional
from fastapi import APIRouter, HTTPException, Query, status
from app.data import movie_store

router = APIRouter()


@router.get("")
def list_movies(
    search: Optional[str] = Query(default=None, description="Title substring search"),
    limit:  int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0,  ge=0),
):
    """Search movies by title. Returns paginated results."""
    results = movie_store.search(search, limit=limit, offset=offset)
    return {"movies": results, "count": len(results), "offset": offset}


@router.get("/{movie_id}")
def get_movie(movie_id: int):
    """Get metadata for a single movie by original MovieLens ID."""
    meta = movie_store.get_by_id(movie_id)
    if meta is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Movie {movie_id} not found.",
        )
    return meta