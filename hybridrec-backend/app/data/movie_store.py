"""
app/data/movie_store.py
-----------------------
Movie metadata lookup. Reads from movies.csv (loaded once at startup).
Used by /movies and /similar endpoints in Phase 7.
"""

import logging
import re
from pathlib import Path
from typing import List, Optional

import pandas as pd

logger = logging.getLogger("hybridrec.data.movie_store")

_movies_df: Optional[pd.DataFrame] = None   # loaded once


def load_movies(movies_csv_path: Path) -> None:
    """Load movies.csv into memory. Call once at startup."""
    global _movies_df
    if not movies_csv_path.exists():
        logger.warning("movies.csv not found at %s", movies_csv_path)
        return
    _movies_df = pd.read_csv(movies_csv_path)
    _movies_df["genres_list"] = _movies_df["genres"].str.split("|")
    _movies_df["release_year"] = _movies_df["title"].apply(_extract_year)
    logger.info("Loaded movie_store: %d movies", len(_movies_df))


def get_by_id(movie_id: int) -> Optional[dict]:
    """Return movie metadata dict for a given original MovieLens movieId."""
    if _movies_df is None:
        return None
    row = _movies_df[_movies_df["movieId"] == movie_id]
    if row.empty:
        return None
    r = row.iloc[0]
    return {
        "movie_id":    int(r["movieId"]),
        "title":       r["title"],
        "genres":      r["genres_list"],
        "release_year": r["release_year"] if pd.notna(r["release_year"]) else None,
    }


def get_by_ids(movie_ids: List[int]) -> List[dict]:
    """Batch lookup for a list of original movieIds. Preserves order."""
    return [m for mid in movie_ids if (m := get_by_id(mid)) is not None]


def search(query: Optional[str], limit: int = 20, offset: int = 0) -> List[dict]:
    """Case-insensitive substring search on movie title."""
    if _movies_df is None:
        return []
    df = _movies_df
    if query:
        mask = df["title"].str.contains(query, case=False, na=False)
        df = df[mask]
    page = df.iloc[offset: offset + limit]
    return [
        {
            "movie_id":    int(r["movieId"]),
            "title":       r["title"],
            "genres":      r["genres_list"],
            "release_year": r["release_year"],
        }
        for _, r in page.iterrows()
    ]


def _extract_year(title: str) -> Optional[int]:
    match = re.search(r"\((\d{4})\)\s*$", str(title))
    if match:
        try:
            return int(match.group(1))
        except (ValueError, OverflowError):
            return None
    return None