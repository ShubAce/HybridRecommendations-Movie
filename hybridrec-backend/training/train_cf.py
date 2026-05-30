"""
training/train_cf.py
--------------------
Trains all collaborative filtering models and logs results to MLflow.

Models trained:
  1. PopularityModel  — non-personalised baseline
  2. SVD              — grid search over n_factors ∈ {64, 128, 256}
  3. ALS              — factors=128 (implicit feedback)

Best SVD checkpoint saved to: checkpoints/cf_svd_128.pkl  (or best found)
Best ALS checkpoint saved to: checkpoints/cf_als_128.pkl

Usage (from hybridrec-backend/):
    python training/train_cf.py

    # Skip ALS (faster, for quick iteration):
    python training/train_cf.py --skip-als

    # Custom factors grid:
    python training/train_cf.py --factors 64 128
"""

import argparse
import logging
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

import mlflow
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.models.collaborative import ALSModel, PopularityModel, SVDModel
from app.utils.metrics import evaluate_all_k

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_cf")

# ── Paths ─────────────────────────────────────────────────────────────────────
PROC_DIR  = PROJECT_ROOT / "data" / "processed"
CKPT_DIR  = PROJECT_ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_URI = "sqlite:///mlflow.db"
EXPERIMENT  = "collaborative_filtering"

EVAL_KS = [5, 10, 20]


# ── Data loading ──────────────────────────────────────────────────────────────


def _mlflow_metric_name(name: str) -> str:
    return name.replace("@", "_at_")


def load_data():
    logger.info("Loading processed data...")
    train = pd.read_parquet(PROC_DIR / "train.parquet")
    val = pd.read_parquet(PROC_DIR / "val.parquet")

    with open(PROC_DIR / "id_maps.pkl", "rb") as f:
        id_maps = pickle.load(f)

    n_users = len(id_maps["user2idx"])
    n_items = len(id_maps["item2idx"])

    logger.info(
        "Train: %d rows | Val: %d rows | Users: %d | Items: %d",
        len(train), len(val), n_users, n_items,
    )
    return train, val, id_maps, n_users, n_items


# ── Ground truth for evaluation ───────────────────────────────────────────────


def build_ground_truth(val: pd.DataFrame, min_rating: float = 4.0) -> Dict[int, Set[int]]:
    """
    Build {user_idx → set of relevant item indices} from the val split.
    Relevant = rated >= min_rating.
    """
    relevant = val[val["rating"] >= min_rating]
    return relevant.groupby("userId")["movieId"].apply(set).to_dict()


def build_seen_items(train: pd.DataFrame) -> Dict[int, Set[int]]:
    """Build {user_idx → set of items seen in train} to exclude from recommendations."""
    pos = train[train["label"] == 1] if "label" in train.columns else train
    return pos.groupby("userId")["movieId"].apply(set).to_dict()


# ── Evaluation helper ─────────────────────────────────────────────────────────

def evaluate_model(model, val_users: List[int], ground_truth: Dict[int, Set[int]],
                   seen_items: Dict[int, Set[int]], n_items: int,
                   top_n: int = 20) -> Dict[str, float]:
    """
    Generate top-N recommendations for all val_users and compute metrics.
    top_n should be >= max(EVAL_KS).
    """
    recommendations: Dict[int, List[int]] = {}

    for uid in val_users:
        if uid not in ground_truth:
            continue
        seen = seen_items.get(uid, set())
        recs = model.recommend(uid, n=top_n, seen_items=seen)
        recommendations[uid] = [r.item_id for r in recs]

    return evaluate_all_k(
        recommendations=recommendations,
        ground_truth=ground_truth,
        ks=EVAL_KS,
        n_items=n_items,
    )


# ── Model trainers ────────────────────────────────────────────────────────────

def train_popularity(train, val, ground_truth, seen_items, n_items):
    logger.info("=" * 55)
    logger.info("Training PopularityModel (baseline)...")

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name="popularity_baseline"):
        mlflow.set_tag("model_type", "popularity")

        t0 = time.time()
        model = PopularityModel()
        model.fit(train)
        train_time = time.time() - t0

        mlflow.log_param("model_type", "popularity")
        mlflow.log_metric("train_time_sec", train_time)

        val_users = list(ground_truth.keys())
        metrics = evaluate_model(model, val_users, ground_truth, seen_items, n_items)

        for k, v in metrics.items():
            mlflow.log_metric(_mlflow_metric_name(k), v)
            logger.info("  %-20s  %.4f", k, v)

        model.save(CKPT_DIR / "popularity_baseline.pkl")
        mlflow.log_artifact(str(CKPT_DIR / "popularity_baseline.pkl"))

    return model, metrics


def train_svd(train, val, ground_truth, seen_items, n_items,
              factors_grid: List[int]) -> SVDModel:
    logger.info("=" * 55)
    logger.info("Training SVD — grid search over n_factors=%s", factors_grid)

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    best_ndcg   = -1.0
    best_model  = None
    best_factors = None

    val_users = list(ground_truth.keys())

    for n_factors in factors_grid:
        run_name = f"svd_factors_{n_factors}"
        logger.info("  SVD n_factors=%d ...", n_factors)

        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("model_type", "svd")
            mlflow.log_params({
                "model_type": "svd",
                "n_factors":  n_factors,
                "n_epochs":   20,
                "lr_all":     0.005,
                "reg_all":    0.02,
            })

            t0 = time.time()
            model = SVDModel(n_factors=n_factors, n_epochs=20)
            model.fit(train)
            train_time = time.time() - t0

            mlflow.log_metric("train_time_sec", train_time)
            logger.info("    Trained in %.1fs", train_time)

            metrics = evaluate_model(model, val_users, ground_truth, seen_items, n_items)

            for k, v in metrics.items():
                mlflow.log_metric(_mlflow_metric_name(k), v)

            ndcg10 = metrics.get("ndcg@10", 0.0)
            logger.info("    NDCG@10 = %.4f  Precision@10 = %.4f  Coverage@10 = %.4f",
                        ndcg10,
                        metrics.get("precision@10", 0),
                        metrics.get("coverage@10", 0))

            ckpt_path = CKPT_DIR / f"cf_svd_{n_factors}.pkl"
            model.save(ckpt_path)
            mlflow.log_artifact(str(ckpt_path))

            if ndcg10 > best_ndcg:
                best_ndcg    = ndcg10
                best_model   = model
                best_factors = n_factors

    logger.info("Best SVD: n_factors=%d  NDCG@10=%.4f", best_factors, best_ndcg)

    if best_model is None:
        raise RuntimeError("No model was successfully trained during the grid search.")

    # Save best as canonical checkpoint
    best_path = CKPT_DIR / "cf_svd_best.pkl"
    best_model.save(best_path)

    # Also save with standard name if it was 128 factors
    if best_factors == 128:
        best_model.save(CKPT_DIR / "cf_svd_128.pkl")
    else:
        # Save a copy with the expected name anyway for downstream compatibility
        best_model.save(CKPT_DIR / "cf_svd_128.pkl")
        logger.info("Note: best factors=%d saved as cf_svd_128.pkl for downstream compatibility",
                    best_factors)

    return best_model


def train_als(train, val, ground_truth, seen_items, n_users, n_items) -> ALSModel:
    logger.info("=" * 55)
    logger.info("Training ALS (implicit feedback)...")

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name="als_factors_128"):
        mlflow.set_tag("model_type", "als")
        mlflow.log_params({
            "model_type":     "als",
            "factors":        128,
            "regularization": 0.01,
            "iterations":     50,
            "alpha":          40.0,
        })

        t0 = time.time()
        model = ALSModel(factors=128, regularization=0.01, iterations=50)
        model.fit(train, n_users=n_users, n_items=n_items)
        train_time = time.time() - t0

        mlflow.log_metric("train_time_sec", train_time)
        logger.info("  Trained in %.1fs", train_time)

        val_users = list(ground_truth.keys())
        metrics = evaluate_model(model, val_users, ground_truth, seen_items, n_items)

        for k, v in metrics.items():
            mlflow.log_metric(_mlflow_metric_name(k), v)

        logger.info("  NDCG@10 = %.4f  Precision@10 = %.4f  Coverage@10 = %.4f",
                    metrics.get("ndcg@10", 0),
                    metrics.get("precision@10", 0),
                    metrics.get("coverage@10", 0))

        ckpt_path = CKPT_DIR / "cf_als_128.pkl"
        model.save(ckpt_path)
        mlflow.log_artifact(str(ckpt_path))

    return model


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train collaborative filtering models")
    parser.add_argument("--factors", nargs="+", type=int, default=[64, 128, 256],
                        help="SVD n_factors grid (default: 64 128 256)")
    parser.add_argument("--skip-als", action="store_true",
                        help="Skip ALS training (faster iteration)")
    parser.add_argument("--val-users-limit", type=int, default=5000,
                        help="Max val users to evaluate (for speed). 0 = all.")
    return parser.parse_args()


def main():
    args = parse_args()
    total_start = time.time()

    logger.info("HybridRec — CF Training Pipeline")
    logger.info("Factors grid: %s  |  Skip ALS: %s", args.factors, args.skip_als)

    # ── Load data ──────────────────────────────────────────────────────────────
    train, val, id_maps, n_users, n_items = load_data()
    ground_truth = build_ground_truth(val, min_rating=4.0)
    seen_items   = build_seen_items(train)

    # Optionally limit val users for speed during development
    val_user_list = sorted(ground_truth.keys())
    if args.val_users_limit > 0:
        val_user_list = val_user_list[:args.val_users_limit]
        ground_truth  = {u: v for u, v in ground_truth.items() if u in val_user_list}
        logger.info("Evaluating on %d val users (limited)", len(val_user_list))
    else:
        logger.info("Evaluating on all %d val users", len(val_user_list))

    # ── 1. Popularity baseline ─────────────────────────────────────────────────
    pop_model, pop_metrics = train_popularity(
        train, val, ground_truth, seen_items, n_items
    )

    # ── 2. SVD grid search ────────────────────────────────────────────────────
    best_svd = train_svd(
        train, val, ground_truth, seen_items, n_items,
        factors_grid=args.factors,
    )

    # ── 3. ALS ────────────────────────────────────────────────────────────────
    best_als = None
    if not args.skip_als:
        best_als = train_als(train, val, ground_truth, seen_items, n_users, n_items)

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - total_start
    logger.info("=" * 55)
    logger.info("Phase 2 training complete in %.1f min", elapsed / 60)
    logger.info("Checkpoints saved to: %s", CKPT_DIR)
    for ckpt in sorted(CKPT_DIR.iterdir()):
        logger.info("  %-35s  %.1f MB", ckpt.name, ckpt.stat().st_size / 1e6)
    logger.info("")
    logger.info("Run `mlflow ui --port 5000` to view experiment results.")
    logger.info("Run `python scripts/verify_phase2.py` to confirm checkpoint.")


if __name__ == "__main__":
    main()