"""
scripts/preprocess.py
---------------------
Runs the full preprocessing pipeline and writes all artifacts to data/processed/.

Usage (from hybridrec-backend/):
    python scripts/preprocess.py

Output:
    data/processed/train.parquet          — training interactions (with negatives + label col)
    data/processed/val.parquet            — validation interactions (positives only)
    data/processed/test.parquet           — test interactions (positives only)
    data/processed/item_features.parquet  — shape (n_items, 1149)
    data/processed/id_maps.pkl            — {'user2idx', 'idx2user', 'item2idx', 'idx2item'}

Runtime estimate: ~8–15 minutes on a modern laptop (genome pivot is the bottleneck).
"""

import logging
import pickle
import sys
import time
from pathlib import Path

import pandas as pd

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.utils.preprocessing import (
    apply_id_maps,
    add_negative_samples,
    build_id_maps,
    build_item_features,
    filter_interactions,
    temporal_split,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("preprocess")

# ── Paths ─────────────────────────────────────────────────────────────────────
RAW_DIR  = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"

RAW_FILES = {
    "ratings":       RAW_DIR / "ratings.csv",
    "movies":        RAW_DIR / "movies.csv",
    "genome_scores": RAW_DIR / "genome-scores.csv",
    "genome_tags":   RAW_DIR / "genome-tags.csv",
}


def _check_raw_files():
    missing = [k for k, p in RAW_FILES.items() if not p.exists()]
    if missing:
        logger.error("Missing raw files: %s", missing)
        logger.error("Run: python scripts/download_data.py")
        sys.exit(1)


def _step(name: str):
    logger.info("=" * 60)
    logger.info("STEP: %s", name)
    logger.info("=" * 60)


def main():
    total_start = time.time()
    logger.info("HybridRec Preprocessing Pipeline starting...")
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    _check_raw_files()

    # ── 1. Load raw data ───────────────────────────────────────────────────────
    _step("1 / 6  Load raw data")

    logger.info("Loading ratings.csv (~25M rows, may take 30s)...")
    t0 = time.time()
    ratings = pd.read_csv(
        RAW_FILES["ratings"],
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
    )
    logger.info("Loaded ratings in %.1fs: shape=%s", time.time() - t0, ratings.shape)

    logger.info("Loading movies.csv...")
    movies = pd.read_csv(RAW_FILES["movies"])

    logger.info("Loading genome-scores.csv (~15M rows, may take 20s)...")
    t0 = time.time()
    genome_scores = pd.read_csv(
        RAW_FILES["genome_scores"],
        dtype={"movieId": "int32", "tagId": "int32", "relevance": "float32"},
    )
    logger.info("Loaded genome-scores in %.1fs: shape=%s", time.time() - t0, genome_scores.shape)

    # ── 2. Filter interactions ─────────────────────────────────────────────────
    _step("2 / 6  Filter interactions")
    ratings = filter_interactions(ratings)

    # ── 3. Temporal split ──────────────────────────────────────────────────────
    _step("3 / 6  Temporal split")
    train_raw, val_raw, test_raw = temporal_split(ratings)

    # ── 4. Build ID maps ───────────────────────────────────────────────────────
    _step("4 / 6  Build ID maps")
    user2idx, idx2user, item2idx, idx2item = build_id_maps(train_raw)

    id_maps = {
        "user2idx": user2idx,
        "idx2user": idx2user,
        "item2idx": item2idx,
        "idx2item": idx2item,
    }

    id_maps_path = PROC_DIR / "id_maps.pkl"
    with open(id_maps_path, "wb") as f:
        pickle.dump(id_maps, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Saved id_maps.pkl  (%d users, %d items)", len(user2idx), len(item2idx))

    # Apply remapping to all splits
    train_mapped = apply_id_maps(train_raw, user2idx, item2idx)
    val_mapped   = apply_id_maps(val_raw,   user2idx, item2idx)
    test_mapped  = apply_id_maps(test_raw,  user2idx, item2idx)

    # ── 5. Item features ───────────────────────────────────────────────────────
    _step("5 / 6  Build item features (genome + genre + year)")
    logger.info("This step takes ~5–10 min due to genome pivot...")
    t0 = time.time()
    item_features = build_item_features(movies, genome_scores, item2idx)
    logger.info("Built item features in %.1fs", time.time() - t0)

    feat_path = PROC_DIR / "item_features.parquet"
    item_features.to_parquet(feat_path, engine="pyarrow", index=True)
    logger.info("Saved item_features.parquet  shape=%s", item_features.shape)

    # ── 6. Negative sampling + save splits ────────────────────────────────────
    _step("6 / 6  Negative sampling + save splits")
    n_items = len(item2idx)

    logger.info("Adding negative samples to train...")
    train_with_neg = add_negative_samples(train_mapped, n_items=n_items, ratio=4)

    # Val and test keep only positives (evaluation uses explicit positives only)
    val_mapped["label"]  = 1
    test_mapped["label"] = 1

    train_path = PROC_DIR / "train.parquet"
    val_path   = PROC_DIR / "val.parquet"
    test_path  = PROC_DIR / "test.parquet"

    train_with_neg.to_parquet(train_path, engine="pyarrow", index=False)
    val_mapped.to_parquet(val_path,       engine="pyarrow", index=False)
    test_mapped.to_parquet(test_path,     engine="pyarrow", index=False)

    logger.info("Saved train.parquet  shape=%s", train_with_neg.shape)
    logger.info("Saved val.parquet    shape=%s", val_mapped.shape)
    logger.info("Saved test.parquet   shape=%s", test_mapped.shape)

    # ── Summary ────────────────────────────────────────────────────────────────
    elapsed = time.time() - total_start
    logger.info("=" * 60)
    logger.info("✅ Preprocessing complete in %.1f minutes", elapsed / 60)
    logger.info("=" * 60)
    logger.info("")
    logger.info("Artifacts written to data/processed/:")
    for p in sorted(PROC_DIR.iterdir()):
        size_mb = p.stat().st_size / 1e6
        logger.info("  %-35s  %6.1f MB", p.name, size_mb)

    logger.info("")
    logger.info("n_users : %d", len(user2idx))
    logger.info("n_items : %d", len(item2idx))
    logger.info("train   : %d rows (pos + neg)", len(train_with_neg))
    logger.info("val     : %d rows", len(val_mapped))
    logger.info("test    : %d rows", len(test_mapped))
    logger.info("features: %d dims per item", item_features.shape[1])


if __name__ == "__main__":
    main()