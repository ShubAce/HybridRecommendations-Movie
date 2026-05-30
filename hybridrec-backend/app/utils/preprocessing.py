"""
app/utils/preprocessing.py
---------------------------
Core preprocessing logic used by scripts/preprocess.py.
All functions are stateless and pure — no side effects, no file I/O.
File I/O lives in scripts/preprocess.py.
"""

import logging
import pickle
import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger("hybridrec.preprocessing")

# ── Constants ──────────────────────────────────────────────────────────────────

# Temporal split boundaries (Unix timestamps)
TRAIN_CUTOFF = pd.Timestamp("2018-01-01").timestamp()  # everything before → train
VAL_CUTOFF   = pd.Timestamp("2018-07-01").timestamp()  # between → val, after → test

MIN_USER_RATINGS = 20   # drop users with fewer ratings
MIN_ITEM_RATINGS = 10   # drop items with fewer ratings
NEG_SAMPLE_RATIO = 4    # negative samples per positive interaction

ALL_GENRES = [
    "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
    "Horror", "IMAX", "Musical", "Mystery", "Romance",
    "Sci-Fi", "Thriller", "War", "Western", "(no genres listed)",
]

GENOME_DIM   = 1128
GENRE_DIM    = len(ALL_GENRES)   # 20
YEAR_DIM     = 1
FEATURE_DIM  = GENOME_DIM + GENRE_DIM + YEAR_DIM  # 1149


# ── Step 1: Filter ─────────────────────────────────────────────────────────────

def filter_interactions(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Remove users with < MIN_USER_RATINGS and items with < MIN_ITEM_RATINGS.
    Iterates until stable (cascading effect).
    """
    logger.info("Filtering: start shape %s", ratings.shape)
    prev_len = -1
    iteration = 0
    while len(ratings) != prev_len:
        prev_len = len(ratings)
        user_counts = ratings["userId"].value_counts()
        valid_users = user_counts[user_counts >= MIN_USER_RATINGS].index
        ratings = ratings[ratings["userId"].isin(valid_users)]

        item_counts = ratings["movieId"].value_counts()
        valid_items = item_counts[item_counts >= MIN_ITEM_RATINGS].index
        ratings = ratings[ratings["movieId"].isin(valid_items)]
        iteration += 1

    logger.info(
        "Filtering done (%d iterations): %d users, %d items, %d interactions",
        iteration,
        ratings["userId"].nunique(),
        ratings["movieId"].nunique(),
        len(ratings),
    )
    return ratings.reset_index(drop=True)


# ── Step 2: Temporal split ─────────────────────────────────────────────────────

def temporal_split(
    ratings: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split by timestamp:
      train : timestamp < 2018-01-01
      val   : 2018-01-01 <= timestamp < 2018-07-01
      test  : timestamp >= 2018-07-01
    """
    train = ratings[ratings["timestamp"] < TRAIN_CUTOFF].copy()
    val   = ratings[(ratings["timestamp"] >= TRAIN_CUTOFF) &
                    (ratings["timestamp"] < VAL_CUTOFF)].copy()
    test  = ratings[ratings["timestamp"] >= VAL_CUTOFF].copy()

    # Only keep val/test users and items that appear in train
    train_users = set(train["userId"].unique())
    train_items = set(train["movieId"].unique())

    val  = val[val["userId"].isin(train_users) & val["movieId"].isin(train_items)]
    test = test[test["userId"].isin(train_users) & test["movieId"].isin(train_items)]

    logger.info(
        "Split → train: %d  val: %d  test: %d",
        len(train), len(val), len(test),
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


# ── Step 3: ID remapping ───────────────────────────────────────────────────────

def build_id_maps(
    train: pd.DataFrame,
) -> Tuple[Dict[int, int], Dict[int, int], Dict[int, int], Dict[int, int]]:
    """
    Map original sparse userId / movieId → contiguous 0-indexed integers.

    Returns:
        user2idx : {original_userId → new_idx}
        idx2user : {new_idx → original_userId}
        item2idx : {original_movieId → new_idx}
        idx2item : {new_idx → original_movieId}
    """
    unique_users = sorted(train["userId"].unique())
    unique_items = sorted(train["movieId"].unique())

    user2idx = {uid: i for i, uid in enumerate(unique_users)}
    idx2user = {i: uid for uid, i in user2idx.items()}
    item2idx = {mid: i for i, mid in enumerate(unique_items)}
    idx2item = {i: mid for mid, i in item2idx.items()}

    logger.info(
        "ID maps: %d users, %d items",
        len(user2idx), len(item2idx),
    )
    return user2idx, idx2user, item2idx, idx2item


def apply_id_maps(
    df: pd.DataFrame,
    user2idx: Dict[int, int],
    item2idx: Dict[int, int],
) -> pd.DataFrame:
    """Replace original IDs with remapped indices. Drops rows with unknown IDs."""
    df = df.copy()
    df = df[df["userId"].isin(user2idx) & df["movieId"].isin(item2idx)]
    df["userId"]  = df["userId"].map(user2idx)
    df["movieId"] = df["movieId"].map(item2idx)
    return df.reset_index(drop=True)


# ── Step 4: Item features ──────────────────────────────────────────────────────

def _extract_year(title: str) -> float:
    """Extract 4-digit year from a title like 'Toy Story (1995)'. Returns NaN if missing."""
    match = re.search(r"\((\d{4})\)\s*$", title)
    return float(match.group(1)) if match else float("nan")


def build_genre_matrix(movies: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode genres from the pipe-separated genres column.

    Returns DataFrame with columns = ALL_GENRES, index = movieId.
    """
    genre_dummies = movies["genres"].str.get_dummies(sep="|")

    # Align to canonical genre list — fill missing genres with 0
    for g in ALL_GENRES:
        if g not in genre_dummies.columns:
            genre_dummies[g] = 0
    genre_dummies = genre_dummies[ALL_GENRES]  # enforce column order
    genre_dummies.index = movies["movieId"]
    return genre_dummies


def build_genome_matrix(
    genome_scores: pd.DataFrame,
    valid_movie_ids: np.ndarray,
    genre_matrix: pd.DataFrame,
) -> pd.DataFrame:
    """
    Pivot genome-scores.csv into a (n_movies × 1128) matrix.
    Impute missing movies using the mean genome vector of their genre cluster.

    Returns DataFrame with index = movieId, columns = tagId_0 ... tagId_1127.
    """
    logger.info("Building genome matrix (pivot)...")
    genome_pivot = (
        genome_scores[genome_scores["movieId"].isin(valid_movie_ids)]
        .pivot(index="movieId", columns="tagId", values="relevance")
    )
    genome_pivot.columns = [f"tag_{c}" for c in genome_pivot.columns]

    # Movies that have genome scores
    scored_ids   = set(genome_pivot.index)
    unscored_ids = set(valid_movie_ids) - scored_ids

    if unscored_ids:
        logger.info("Imputing genome for %d movies without genome scores...", len(unscored_ids))
        # For each unscored movie, use the mean vector of movies in the same primary genre
        genre_cols = ALL_GENRES

        imputed_rows = []
        for mid in unscored_ids:
            if mid not in genre_matrix.index:
                # No genre info either — use global mean
                row = genome_pivot.mean()
            else:
                movie_genres = genre_matrix.loc[mid]
                primary_genre = movie_genres[movie_genres == 1].index.tolist()
                if not primary_genre:
                    row = genome_pivot.mean()
                else:
                    # Movies in the same primary genre that have genome scores
                    same_genre_ids = genre_matrix[
                        genre_matrix[primary_genre[0]] == 1
                    ].index
                    same_genre_scored = [
                        m for m in same_genre_ids if m in scored_ids
                    ]
                    if same_genre_scored:
                        row = genome_pivot.loc[same_genre_scored].mean()
                    else:
                        row = genome_pivot.mean()

            imputed_rows.append(pd.Series(row, name=mid))

        imputed_df = pd.DataFrame(imputed_rows)
        imputed_df.index.name = "movieId"
        genome_pivot = pd.concat([genome_pivot, imputed_df])

    genome_pivot = genome_pivot.loc[valid_movie_ids].fillna(0.0)
    logger.info("Genome matrix shape: %s", genome_pivot.shape)
    return genome_pivot


def build_item_features(
    movies: pd.DataFrame,
    genome_scores: pd.DataFrame,
    item2idx: Dict[int, int],
) -> pd.DataFrame:
    """
    Build the full item feature matrix: genome (1128) + genre (20) + year (1) = 1149 dims.

    Returns DataFrame indexed by new item index (0-indexed), columns named:
        tag_1 ... tag_1128 | genre_Action ... genre_(no genres listed) | year_norm
    """
    valid_original_ids = np.array(sorted(item2idx.keys()))

    # ── Genre one-hot ──────────────────────────────────────────────────────────
    logger.info("Building genre one-hot matrix...")
    movies_filtered = movies[movies["movieId"].isin(valid_original_ids)].copy()
    genre_matrix = build_genre_matrix(movies_filtered)
    genre_matrix.columns = [f"genre_{g}" for g in ALL_GENRES]

    # ── Release year (normalised) ──────────────────────────────────────────────
    logger.info("Extracting release years...")
    year_series = movies_filtered.set_index("movieId")["title"].apply(_extract_year)
    year_series.name = "year"

    # Fill NaN years with median
    median_year = year_series.dropna().median()
    year_series = year_series.fillna(median_year)

    # Min-max normalise to [0, 1]
    scaler = MinMaxScaler()
    year_norm = pd.Series(
        scaler.fit_transform(year_series.values.reshape(-1, 1)).flatten(),
        index=year_series.index,
        name="year_norm",
    )

    # ── Genome scores ──────────────────────────────────────────────────────────
    genome_matrix = build_genome_matrix(genome_scores, valid_original_ids, genre_matrix)

    # ── Combine ────────────────────────────────────────────────────────────────
    logger.info("Concatenating feature matrices...")
    item_features = pd.concat(
        [
            genome_matrix,
            genre_matrix.loc[valid_original_ids],
            year_norm.loc[valid_original_ids].rename("year_norm"),
        ],
        axis=1,
    )

    # Remap index from original movieId → new 0-indexed id
    item_features.index = item_features.index.map(item2idx)
    item_features.index.name = "item_idx"
    item_features = item_features.sort_index()

    assert item_features.shape[1] == FEATURE_DIM, (
        f"Expected {FEATURE_DIM} features, got {item_features.shape[1]}"
    )
    logger.info("Item features shape: %s  (expected n_items × %d)", item_features.shape, FEATURE_DIM)
    return item_features


# ── Step 5: Negative sampling ──────────────────────────────────────────────────

def add_negative_samples(
    train: pd.DataFrame,
    n_items: int,
    ratio: int = NEG_SAMPLE_RATIO,
    seed: int = 42,
) -> pd.DataFrame:
    """
    For each (user, pos_item) interaction in train, sample `ratio` unrated items.
    Adds a binary `label` column: 1 = positive, 0 = negative.

    Note: We use a fast approximate approach — for users with very sparse histories,
    random samples are overwhelmingly likely to be truly unrated.
    Exact filtering would be too slow at 25M-row scale.

    Returns train DataFrame with label column + negative rows appended.
    """
    logger.info(
        "Adding negative samples (ratio=%d) to %d positive interactions...",
        ratio, len(train),
    )
    rng = np.random.default_rng(seed)

    # Positive rows
    pos = train.copy()
    pos["label"] = 1

    # Build per-user set of rated items for exact exclusion
    # (only do this for a subset to keep memory reasonable)
    user_items = train.groupby("userId")["movieId"].apply(set).to_dict()

    neg_rows = []
    unique_users = train["userId"].unique()

    for uid in unique_users:
        rated = user_items[uid]
        n_pos = len(rated)
        n_neg_needed = n_pos * ratio

        # Sample candidates — oversample by 2x to account for collisions
        candidates = rng.integers(0, n_items, size=n_neg_needed * 2)
        # Filter out rated items
        neg_items = [c for c in candidates if c not in rated][:n_neg_needed]

        # If we didn't get enough (rare), pad with more random samples
        while len(neg_items) < n_neg_needed:
            extra = rng.integers(0, n_items, size=n_neg_needed)
            neg_items += [c for c in extra if c not in rated]
        neg_items = neg_items[:n_neg_needed]

        for item_id in neg_items:
            neg_rows.append({"userId": uid, "movieId": item_id, "label": 0})

    neg_df = pd.DataFrame(neg_rows)
    result  = pd.concat([pos, neg_df], ignore_index=True)

    logger.info(
        "Negative sampling done: %d positives + %d negatives = %d total",
        len(pos), len(neg_df), len(result),
    )
    return result.sample(frac=1, random_state=seed).reset_index(drop=True)