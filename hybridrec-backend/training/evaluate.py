"""
training/evaluate.py
---------------------
Full offline evaluation suite — Phase 6.

Evaluates ALL models on the test set:
  - Popularity baseline
  - SVD (CF)
  - Hybrid Weighted
  - Hybrid Neural
  - Cold Start MLP (vs Popularity)

Produces:
  results/evaluation_results.csv   — full metrics at K=5,10,20
  results/bias_audit.csv           — fairness breakdown by segment

Usage:
    python training/evaluate.py
    python training/evaluate.py --k 10 --max-users 2000   # fast debug
"""

import argparse
import logging
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation.bias_audit import run_full_audit
from app.models.cold_start import ColdStartModel, simulate_quiz_answers
from app.models.collaborative import PopularityModel, SVDModel
from app.models.content_based import ContentBasedModel
from app.models.hybrid import NeuralHybridModel, WeightedHybridModel
from app.utils.metrics import evaluate_all_k

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("evaluate")

PROC_DIR    = PROJECT_ROOT / "data" / "processed"
CKPT_DIR    = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

MOVIES_CSV = str(PROJECT_ROOT / "data" / "raw" / "movies.csv")


# ── Data helpers ──────────────────────────────────────────────────────────────

def load_all_data():
    logger.info("Loading processed data...")
    train = pd.read_parquet(PROC_DIR / "train.parquet")
    test  = pd.read_parquet(PROC_DIR / "test.parquet")
    with open(PROC_DIR / "id_maps.pkl", "rb") as f:
        id_maps = pickle.load(f)
    n_users = len(id_maps["user2idx"])
    n_items = len(id_maps["item2idx"])
    logger.info("Train: %d  Test: %d  Users: %d  Items: %d",
                len(train), len(test), n_users, n_items)
    return train, test, id_maps, n_users, n_items


def build_ground_truth(
    test: pd.DataFrame,
    min_rating: float = 4.0,
) -> Dict[int, Set[int]]:
    return (
        test[test["rating"] >= min_rating]
        .groupby("userId")["movieId"]
        .apply(set)
        .to_dict()
    )


def build_seen_items(train: pd.DataFrame) -> Dict[int, Set[int]]:
    pos = train[train["label"] == 1] if "label" in train.columns else train
    return pos.groupby("userId")["movieId"].apply(set).to_dict()


# ── Model loader ──────────────────────────────────────────────────────────────

def load_models(train: pd.DataFrame, id_maps: Dict, n_users: int, n_items: int):
    logger.info("Loading model checkpoints...")
    models = {}

    pos = train[train["label"] == 1] if "label" in train.columns else train
    user_activity   = pos.groupby("userId").size().to_dict()
    item_popularity = pos.groupby("movieId").size().to_dict()

    # Popularity
    pop_path = CKPT_DIR / "popularity_baseline.pkl"
    if pop_path.exists():
        models["popularity"] = PopularityModel.load(pop_path)
        logger.info("Loaded PopularityModel")

    # SVD
    svd_path = CKPT_DIR / "cf_svd_128.pkl"
    if svd_path.exists():
        svd = SVDModel.load(svd_path)
        models["svd"] = svd
        logger.info("Loaded SVDModel (n_factors=%d)", svd.n_factors)
    else:
        svd = None

    # Content-based
    cb_path = CKPT_DIR / "content_emb_v1.pt"
    if cb_path.exists():
        cb = ContentBasedModel.load(cb_path)
        logger.info("Loaded ContentBasedModel")
    else:
        cb = None

    # Hybrid Weighted
    hw_path = CKPT_DIR / "hybrid_weighted_best.pkl"
    if hw_path.exists() and svd and cb:
        hw = WeightedHybridModel.load(hw_path)
        hw.init(svd, cb, user_activity, item_popularity)
        models["hybrid_weighted"] = hw
        logger.info("Loaded WeightedHybridModel (alpha=%.1f)", hw.alpha)

    # Hybrid Neural
    hn_path = CKPT_DIR / "hybrid_neural_v1.pt"
    if hn_path.exists() and svd and cb:
        hn = NeuralHybridModel.load(hn_path)
        hn.init(svd, cb, user_activity, item_popularity, mlp=hn._mlp)
        models["hybrid_neural"] = hn
        logger.info("Loaded NeuralHybridModel")

    # Cold Start (stored separately — evaluated differently)
    cs_path = CKPT_DIR / "cold_start_mlp_v1.pt"
    if cs_path.exists():
        cs = ColdStartModel.load(cs_path)
        models["_cold_start"] = cs   # prefixed _ to skip main eval loop
        logger.info("Loaded ColdStartModel")

    if cb:
        models["_cb"] = cb   # needed for cold start eval

    return models, svd, cb


# ── Generate recommendations ──────────────────────────────────────────────────

def generate_recommendations(
    model,
    model_name: str,
    eval_users: List[int],
    seen_items: Dict[int, Set[int]],
    top_n: int = 20,
) -> Dict[int, List[int]]:
    """Generate top_n recs for all eval_users."""
    recs = {}
    t0   = time.time()

    for i, uid in enumerate(eval_users):
        seen = seen_items.get(uid, set())
        try:
            r = model.recommend(uid, n=top_n, seen_items=seen)
            recs[uid] = [x.item_id for x in r]
        except Exception:
            recs[uid] = []

        if (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            logger.info("  %s: %d/%d users (%.1fs)", model_name, i+1, len(eval_users), elapsed)

    logger.info("  %s: done — %d users in %.1fs", model_name, len(eval_users), time.time()-t0)
    return recs


def generate_cold_start_recs(
    cs_model: ColdStartModel,
    cb_model: ContentBasedModel,
    eval_users: List[int],
    test: pd.DataFrame,
    id_maps: Dict,
    top_n: int = 20,
) -> Dict[int, List[int]]:
    """
    For each eval user, simulate quiz answers from their TEST ratings
    (treating them as a brand-new user who reveals preferences via quiz).
    """
    item2idx = id_maps["item2idx"]

    test_ratings = (
        test.groupby("userId")
        .apply(lambda df: dict(zip(df["movieId"], df["rating"])), include_groups=False)
        .to_dict()
    )

    recs = {}
    for uid in eval_users:
        user_test_ratings = test_ratings.get(uid, {})
        answers = simulate_quiz_answers(user_test_ratings, item2idx)
        if answers is None:
            answers = np.array([0.5] * 5, dtype=np.float32)

        pseudo_vec = cs_model.answers_to_vector(answers.tolist())
        r = cb_model.score_items_for_user_vector(pseudo_vec, n=top_n)
        recs[uid] = [x.item_id for x in r]

    return recs


# ── Main evaluation ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k",         type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--max-users", type=int, default=0,
                        help="Limit eval users (0 = all). Use 2000 for fast debug.")
    parser.add_argument("--top-n",     type=int, default=20)
    parser.add_argument("--skip-bias", action="store_true")
    args = parser.parse_args()

    total_start = time.time()
    logger.info("HybridRec — Full Evaluation Suite (Phase 6)")
    logger.info("K values: %s | Max users: %s | Top-N: %d",
                args.k, args.max_users or "all", args.top_n)

    # ── Load data ──────────────────────────────────────────────────────────────
    train, test, id_maps, n_users, n_items = load_all_data()
    ground_truth = build_ground_truth(test, min_rating=4.0)
    seen_items   = build_seen_items(train)

    # Restrict to users with >= 1 relevant test item
    eval_users = sorted(ground_truth.keys())
    logger.info("Test users with >= 1 relevant item: %d", len(eval_users))

    if args.max_users > 0:
        rng = np.random.default_rng(42)
        eval_users = rng.choice(eval_users, size=min(args.max_users, len(eval_users)),
                                replace=False).tolist()
        logger.info("Limiting to %d users for speed", len(eval_users))
        ground_truth = {u: v for u, v in ground_truth.items() if u in eval_users}

    # ── Load models ────────────────────────────────────────────────────────────
    models, svd, cb = load_models(train, id_maps, n_users, n_items)

    # Separate internal models
    cs_model = models.pop("_cold_start", None)
    cb_model = models.pop("_cb", None)

    # ── Generate recommendations for all standard models ───────────────────────
    logger.info("=" * 55)
    logger.info("Generating recommendations for %d users...", len(eval_users))

    all_recs: Dict[str, Dict[int, List[int]]] = {}

    for model_name, model in models.items():
        logger.info("Model: %s", model_name)
        all_recs[model_name] = generate_recommendations(
            model, model_name, eval_users, seen_items, top_n=args.top_n
        )

    # Cold start evaluation
    if cs_model and cb_model:
        logger.info("Model: cold_start")
        all_recs["cold_start"] = generate_cold_start_recs(
            cs_model, cb_model, eval_users, test, id_maps, top_n=args.top_n
        )

    # ── Compute metrics ────────────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("Computing metrics...")

    eval_rows = []
    for model_name, recs in all_recs.items():
        metrics = evaluate_all_k(
            recommendations=recs,
            ground_truth=ground_truth,
            ks=args.k,
            n_items=n_items,
        )
        row = {"model": model_name, **metrics}
        eval_rows.append(row)

        ndcg10 = metrics.get("ndcg@10", 0)
        prec10 = metrics.get("precision@10", 0)
        cov10  = metrics.get("coverage@10", 0)
        logger.info(
            "  %-20s  NDCG@10=%.4f  Prec@10=%.4f  Cov@10=%.4f",
            model_name, ndcg10, prec10, cov10,
        )

    eval_df = pd.DataFrame(eval_rows).set_index("model")
    eval_path = RESULTS_DIR / "evaluation_results.csv"
    eval_df.to_csv(eval_path)
    logger.info("Saved evaluation_results.csv")

    # ── Bias audit ─────────────────────────────────────────────────────────────
    if not args.skip_bias:
        logger.info("=" * 55)
        logger.info("Running bias audit...")

        # Use subset of models for audit (skip cold_start which has different semantics)
        audit_recs = {k: v for k, v in all_recs.items()
                      if k not in ["cold_start"]}

        audit_df = run_full_audit(
            recommendations_by_model=audit_recs,
            ground_truth=ground_truth,
            train=train,
            id_maps=id_maps,
            n_items=n_items,
            movies_csv_path=MOVIES_CSV,
            k=10,
            max_users_per_segment=min(500, len(eval_users)),
        )

        audit_path = RESULTS_DIR / "bias_audit.csv"
        audit_df.to_csv(audit_path, index=False)
        logger.info("Saved bias_audit.csv")

        # Print summary table
        logger.info("\n  Bias Audit Summary — NDCG@10 by User Activity:")
        activity_df = audit_df[audit_df["segment_type"] == "user_activity"]
        pivot = activity_df.pivot(index="segment", columns="model", values="ndcg")
        logger.info("\n%s", pivot.round(4).to_string())

        logger.info("\n  Bias Audit Summary — NDCG@10 by Item Popularity:")
        pop_df = audit_df[audit_df["segment_type"] == "item_popularity"]
        pivot2 = pop_df.pivot(index="segment", columns="model", values="ndcg")
        logger.info("\n%s", pivot2.round(4).to_string())

    # ── Final summary ──────────────────────────────────────────────────────────
    elapsed = time.time() - total_start
    logger.info("=" * 55)
    logger.info("Evaluation complete in %.1f min", elapsed / 60)
    logger.info("\nFinal Results (NDCG@10):")
    logger.info("-" * 40)
    for row in sorted(eval_rows, key=lambda x: x.get("ndcg@10", 0), reverse=True):
        logger.info("  %-22s  %.4f", row["model"], row.get("ndcg@10", 0))

    logger.info("\nArtifacts:")
    for p in sorted(RESULTS_DIR.iterdir()):
        logger.info("  %s  (%.1f KB)", p.name, p.stat().st_size / 1e3)

    logger.info("Run: python scripts/verify_phase6.py")


if __name__ == "__main__":
    main()