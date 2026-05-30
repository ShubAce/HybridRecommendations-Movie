"""
app/evaluation/bias_audit.py
------------------------------
Fairness / bias audit across user segments and item popularity buckets.

Evaluates NDCG@10 per:
  - User activity level  : Casual (20-50), Regular (50-200), Power (>200)
  - Item popularity      : Head (top 10%), Torso (10-50%), Tail (bottom 50%)
  - Genre groups         : Drama, Comedy, Action, Thriller, Sci-Fi, Horror
"""

import logging
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from app.utils.metrics import ndcg_at_k, precision_at_k, recall_at_k

logger = logging.getLogger("hybridrec.evaluation.bias_audit")


# ── Segment definitions ────────────────────────────────────────────────────────

USER_ACTIVITY_BINS = {
    "Casual (20-50)":    (20,   50),
    "Regular (50-200)":  (50,  200),
    "Power (>200)":      (200, 999999),
}

ITEM_POPULARITY_BINS = {
    "Head (top 10%)":      "head",
    "Torso (10%-50%)":     "torso",
    "Tail (bottom 50%)":   "tail",
}

AUDIT_GENRES = [
    "Drama", "Comedy", "Action", "Thriller",
    "Sci-Fi", "Horror", "Romance", "Animation",
]


# ── Segment builders ──────────────────────────────────────────────────────────

def build_user_activity_segments(
    train: pd.DataFrame,
) -> Dict[str, List[int]]:
    """Return {segment_name → list of user_idx} based on training interaction count."""
    pos = train[train["label"] == 1] if "label" in train.columns else train
    counts = pos.groupby("userId").size()

    segments = {}
    for name, (lo, hi) in USER_ACTIVITY_BINS.items():
        mask = (counts >= lo) & (counts < hi)
        segments[name] = counts[mask].index.tolist()

    for name, users in segments.items():
        logger.info("User segment %-22s : %d users", name, len(users))
    return segments


def build_item_popularity_segments(
    train: pd.DataFrame,
    n_items: int,
) -> Dict[str, Set[int]]:
    """
    Return {segment_name → set of item_idx} based on training popularity.
    Head = top 10% most rated, Torso = 10-50%, Tail = bottom 50%.
    """
    pos = train[train["label"] == 1] if "label" in train.columns else train
    counts = pos.groupby("movieId").size().sort_values(ascending=False)

    total = len(counts)
    head_n  = int(total * 0.10)
    torso_n = int(total * 0.50)

    head_items  = set(counts.iloc[:head_n].index.tolist())
    torso_items = set(counts.iloc[head_n:torso_n].index.tolist())
    tail_items  = set(counts.iloc[torso_n:].index.tolist())

    logger.info("Item segments — Head: %d  Torso: %d  Tail: %d",
                len(head_items), len(torso_items), len(tail_items))
    return {
        "Head (top 10%)":    head_items,
        "Torso (10%-50%)":   torso_items,
        "Tail (bottom 50%)": tail_items,
    }


def build_genre_item_map(
    movies_csv_path: str,
    id_maps: Dict,
    genres: List[str] = AUDIT_GENRES,
) -> Dict[str, Set[int]]:
    """
    Return {genre → set of internal item_idx} from movies.csv.
    """
    try:
        movies = pd.read_csv(movies_csv_path)
    except FileNotFoundError:
        logger.warning("movies.csv not found at %s — skipping genre audit", movies_csv_path)
        return {}

    item2idx = id_maps["item2idx"]
    genre_map = {g: set() for g in genres}

    for _, row in movies.iterrows():
        orig_id = row["movieId"]
        if orig_id not in item2idx:
            continue
        item_idx = item2idx[orig_id]
        for genre in genres:
            if genre in str(row.get("genres", "")):
                genre_map[genre].add(item_idx)

    for genre, items in genre_map.items():
        logger.info("Genre %-15s : %d items", genre, len(items))
    return genre_map


# ── Per-segment evaluation ────────────────────────────────────────────────────

def evaluate_segment(
    recommendations: Dict[int, List[int]],
    ground_truth: Dict[int, Set[int]],
    user_segment: List[int],
    item_filter: Optional[Set[int]] = None,
    k: int = 10,
) -> Dict[str, float]:
    """
    Compute NDCG@K, Precision@K, Recall@K for a subset of users.
    If item_filter is provided, only count relevant items in that set.

    Args:
        recommendations : {user_idx → top-N item list}
        ground_truth    : {user_idx → set of relevant items}
        user_segment    : list of user indices to evaluate
        item_filter     : if set, restrict relevant items to this set
        k               : cutoff

    Returns:
        Dict with ndcg, precision, recall, n_users
    """
    ndcgs, precs, recs = [], [], []

    for uid in user_segment:
        if uid not in recommendations or uid not in ground_truth:
            continue
        recs_list = recommendations[uid]
        relevant  = ground_truth[uid]

        if item_filter is not None:
            relevant = relevant & item_filter

        if not relevant:
            continue

        ndcgs.append(ndcg_at_k(recs_list, relevant, k))
        precs.append(precision_at_k(recs_list, relevant, k))
        recs.append(recall_at_k(recs_list, relevant, k))

    if not ndcgs:
        return {"ndcg": 0.0, "precision": 0.0, "recall": 0.0, "n_users": 0}

    return {
        "ndcg":      float(np.mean(ndcgs)),
        "precision": float(np.mean(precs)),
        "recall":    float(np.mean(recs)),
        "n_users":   len(ndcgs),
    }


# ── Full audit ─────────────────────────────────────────────────────────────────

def run_full_audit(
    recommendations_by_model: Dict[str, Dict[int, List[int]]],
    ground_truth: Dict[int, Set[int]],
    train: pd.DataFrame,
    id_maps: Dict,
    n_items: int,
    movies_csv_path: str,
    k: int = 10,
    max_users_per_segment: int = 1000,
) -> pd.DataFrame:
    """
    Run the full bias audit across all segments for all models.

    Args:
        recommendations_by_model : {model_name → {user_idx → item_list}}
        ground_truth             : {user_idx → set of relevant items}
        train                    : training DataFrame
        id_maps                  : id maps dict
        n_items                  : total catalog size
        movies_csv_path          : path to movies.csv
        k                        : eval cutoff
        max_users_per_segment    : cap users per segment for speed

    Returns:
        pd.DataFrame with columns: model, segment_type, segment, ndcg, precision, recall, n_users
    """
    rng = np.random.default_rng(42)

    # Build segments
    user_segments   = build_user_activity_segments(train)
    item_segments   = build_item_popularity_segments(train, n_items)
    genre_item_map  = build_genre_item_map(movies_csv_path, id_maps)

    rows = []

    for model_name, recs in recommendations_by_model.items():
        logger.info("Auditing model: %s", model_name)

        # ── 1. User activity segments ──────────────────────────────────────────
        for seg_name, users in user_segments.items():
            # Cap for speed
            if len(users) > max_users_per_segment:
                users = rng.choice(users, size=max_users_per_segment,
                                   replace=False).tolist()
            result = evaluate_segment(recs, ground_truth, users, k=k)
            rows.append({
                "model":        model_name,
                "segment_type": "user_activity",
                "segment":      seg_name,
                **result,
            })

        # ── 2. Item popularity segments ────────────────────────────────────────
        all_users = list(recs.keys())
        if len(all_users) > max_users_per_segment:
            all_users = rng.choice(all_users, size=max_users_per_segment,
                                   replace=False).tolist()

        for seg_name, item_set in item_segments.items():
            result = evaluate_segment(
                recs, ground_truth, all_users,
                item_filter=item_set, k=k,
            )
            rows.append({
                "model":        model_name,
                "segment_type": "item_popularity",
                "segment":      seg_name,
                **result,
            })

        # ── 3. Genre segments ──────────────────────────────────────────────────
        for genre, item_set in genre_item_map.items():
            if not item_set:
                continue
            result = evaluate_segment(
                recs, ground_truth, all_users,
                item_filter=item_set, k=k,
            )
            rows.append({
                "model":        model_name,
                "segment_type": "genre",
                "segment":      genre,
                **result,
            })

    audit_df = pd.DataFrame(rows)
    logger.info("Bias audit complete: %d rows", len(audit_df))
    return audit_df