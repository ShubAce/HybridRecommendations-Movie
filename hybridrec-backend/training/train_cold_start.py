"""
training/train_cold_start.py
-----------------------------
Trains the Cold Start MLP.

Pipeline:
  1. Load train.parquet + SVD checkpoint
  2. For each user with >= 50 ratings, simulate 5 quiz answers from ratings
  3. Target = their SVD latent vector (128-d)
  4. Train ColdStartMLP with MSE loss for 50 epochs
  5. Evaluate: NDCG@10 when using pseudo-vector vs popularity fallback
  6. Save checkpoint → checkpoints/cold_start_mlp_v1.pt

Usage:
    python training/train_cold_start.py
    python training/train_cold_start.py --epochs 10 --max-users 5000   # fast debug
"""

import argparse
import logging
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.models.cold_start import (
    ColdStartMLP,
    ColdStartModel,
    build_synthetic_dataset,
    simulate_quiz_answers,
    QUIZ_QUESTIONS,
    OUTPUT_DIM,
)
from app.models.collaborative import PopularityModel, SVDModel
from app.utils.metrics import evaluate_all_k, ndcg_at_k

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_cold_start")

PROC_DIR   = PROJECT_ROOT / "data" / "processed"
CKPT_DIR   = PROJECT_ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
# Use a file:// URI for MLflow on local filesystems (fixes Windows paths)
MLFLOW_URI = (PROJECT_ROOT / "mlruns").as_uri()
EXPERIMENT = "cold_start"
EVAL_KS    = [5, 10, 20]


# ── Cold Start Evaluation ─────────────────────────────────────────────────────

def evaluate_cold_start(
    cs_model: ColdStartModel,
    pop_model: PopularityModel,
    cb_model,
    val: pd.DataFrame,
    id_maps: Dict,
    n_items: int,
    n_eval_users: int = 500,
    seed: int = 99,
) -> Dict[str, Any]:
    """
    Evaluate cold start vs popularity fallback on a held-out set of users
    treated as "new" (we hide their history and give only quiz answers).

    Strategy:
      - Sample n_eval_users from val
      - Simulate their quiz answers from val ratings
      - Generate recs using (a) cold start pseudo-vector and (b) popularity
      - Compare NDCG@10 on their held-out val positives
    """
    rng = np.random.default_rng(seed)
    item2idx = id_maps["item2idx"]

    # Ground truth from val (items rated >= 4.0)
    ground_truth = (
        val[val["rating"] >= 4.0]
        .groupby("userId")["movieId"]
        .apply(set)
        .to_dict()
    )

    # Build per-user val ratings for quiz simulation
    val_user_ratings = (
        val.groupby("userId")
        .apply(lambda df: dict(zip(df["movieId"], df["rating"])))
        .to_dict()
    )

    eligible_users = [u for u in ground_truth.keys() if u in val_user_ratings]
    if len(eligible_users) > n_eval_users:
        eligible_users = rng.choice(eligible_users, size=n_eval_users, replace=False).tolist()

    cs_recs_all  = {}
    pop_recs_all = {}

    for uid in eligible_users:
        gt = ground_truth.get(uid, set())
        if not gt:
            continue

        # Simulate quiz answers from this user's val ratings
        answers = simulate_quiz_answers(val_user_ratings[uid], item2idx)
        if answers is None:
            # Fall back to neutral answers
            answers = np.array([0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)

        # Cold start recommendations
        try:
            pseudo_vec = cs_model.answers_to_vector(answers.tolist())
            cs_recs    = cb_model.score_items_for_user_vector(pseudo_vec, n=20)
            cs_recs_all[uid] = [r.item_id for r in cs_recs]
        except Exception:
            continue

        # Popularity fallback (no personalisation)
        pop_recs = pop_model.recommend(uid, n=20)
        pop_recs_all[uid] = [r.item_id for r in pop_recs]

    gt_filtered = {u: v for u, v in ground_truth.items()
                   if u in cs_recs_all and u in pop_recs_all}

    cs_metrics  = evaluate_all_k(cs_recs_all,  gt_filtered, ks=EVAL_KS, n_items=n_items)
    pop_metrics = evaluate_all_k(pop_recs_all, gt_filtered, ks=EVAL_KS, n_items=n_items)

    logger.info("\n  Cold Start vs Popularity Fallback (%d users):", len(gt_filtered))
    logger.info("  %-25s  %-15s  %-15s  %s", "Metric", "Cold Start", "Popularity", "Lift")
    for k in [f"ndcg@{k}" for k in EVAL_KS]:
        cs_v  = cs_metrics.get(k, 0)
        pop_v = pop_metrics.get(k, 0)
        lift  = (cs_v - pop_v) / max(pop_v, 1e-8) * 100
        logger.info("  %-25s  %-15.4f  %-15.4f  %+.1f%%", k, cs_v, pop_v, lift)

    return {
        "cold_start":  cs_metrics,
        "popularity":  pop_metrics,
        "n_eval_users": len(gt_filtered),
    }


# ── Qualitative check ─────────────────────────────────────────────────────────

def qualitative_check(cs_model: ColdStartModel, cb_model, id_maps: Dict) -> None:
    """Show recommendations for 3 synthetic user personas."""
    idx2item = id_maps["idx2item"]
    movies_path = PROJECT_ROOT / "data" / "raw" / "movies.csv"
    if not movies_path.exists():
        return
    movies = pd.read_csv(movies_path).set_index("movieId")["title"].to_dict()

    personas: List[Dict[str, Any]] = [
        {
            "name":    "Action Fan",
            "answers": [0.0, 0.0, 1.0, 0.0, 0.0],  # prefers Dark Knight, Inception, Endgame, Godfather, Interstellar
            "desc":    "Chose action/blockbuster in every question",
        },
        {
            "name":    "Drama Lover",
            "answers": [1.0, 1.0, 0.0, 0.0, 1.0],  # Before Sunrise, Forrest Gump, Parasite, Godfather, When Harry Met Sally
            "desc":    "Chose intimate drama / character-driven in every question",
        },
        {
            "name":    "Balanced",
            "answers": [0.5, 0.5, 0.5, 0.5, 0.5],  # no preference
            "desc":    "No strong preference — neutral on everything",
        },
    ]

    logger.info("\n  ── Qualitative Persona Check ──")
    for persona in personas:
        pseudo_vec = cs_model.answers_to_vector(persona["answers"])
        recs       = cb_model.score_items_for_user_vector(pseudo_vec, n=7)
        logger.info("\n  Persona: %s (%s)", persona["name"], persona["desc"])
        for r in recs:
            orig  = idx2item.get(r.item_id)
            title = movies.get(orig, f"idx={r.item_id}")
            logger.info("    %s  (score=%.3f)", title[:50], r.score)


# ── Training ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",         type=int,   default=50)
    parser.add_argument("--lr",             type=float, default=5e-4)
    parser.add_argument("--batch-size",     type=int,   default=512)
    parser.add_argument("--val-split",      type=float, default=0.1)
    parser.add_argument("--min-ratings",    type=int,   default=50)
    parser.add_argument("--max-users",      type=int,   default=150_000)
    parser.add_argument("--n-eval-users",   type=int,   default=500)
    args = parser.parse_args()

    total_start = time.time()
    logger.info("HybridRec — Cold Start Training")
    logger.info("Epochs: %d | LR: %.5f | Min ratings: %d | Max users: %d",
                args.epochs, args.lr, args.min_ratings, args.max_users)

    # ── 1. Load data + models ──────────────────────────────────────────────────
    logger.info("Loading train data and checkpoints...")
    train = pd.read_parquet(PROC_DIR / "train.parquet")
    val   = pd.read_parquet(PROC_DIR / "val.parquet")

    with open(PROC_DIR / "id_maps.pkl", "rb") as f:
        id_maps = pickle.load(f)

    n_items = len(id_maps["item2idx"])

    svd = SVDModel.load(CKPT_DIR / "cf_svd_128.pkl")
    pop = PopularityModel.load(CKPT_DIR / "popularity_baseline.pkl")

    from app.models.content_based import ContentBasedModel
    cb = ContentBasedModel.load(CKPT_DIR / "content_emb_v1.pt")

    # ── 2. Build synthetic training dataset ───────────────────────────────────
    X, y = build_synthetic_dataset(
        train=train,
        svd_model=svd,
        id_maps=id_maps,
        min_ratings=args.min_ratings,
        max_users=args.max_users,
    )

    if y.shape[1] != OUTPUT_DIM:
        if y.shape[1] < OUTPUT_DIM:
            y = np.pad(y, ((0, 0), (0, OUTPUT_DIM - y.shape[1])), mode="constant")
        else:
            y = y[:, :OUTPUT_DIM]
        logger.info("Adjusted cold-start targets to y=%s", y.shape)

    logger.info("Dataset: X=%s  y=%s", X.shape, y.shape)

    # ── 3. Train/val split ─────────────────────────────────────────────────────
    X_tensor = torch.from_numpy(X)
    y_tensor = torch.from_numpy(y)
    full_ds  = TensorDataset(X_tensor, y_tensor)

    n_val   = int(len(full_ds) * args.val_split)
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=0)

    logger.info("Train pairs: %d  Val pairs: %d", n_train, n_val)

    # ── 4. Model + loss + optimiser ───────────────────────────────────────────
    mlp       = ColdStartMLP(input_dim=5, output_dim=OUTPUT_DIM)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(mlp.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    n_params = sum(p.numel() for p in mlp.parameters())
    logger.info("ColdStartMLP params: %d", n_params)

    # ── 5. Training loop ───────────────────────────────────────────────────────
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    best_val_loss = float("inf")
    best_state    = None

    with mlflow.start_run(run_name="cold_start_mlp_v1"):
        mlflow.set_tag("model_type", "cold_start_mlp")
        mlflow.log_params({
            "epochs":      args.epochs,
            "lr":          args.lr,
            "batch_size":  args.batch_size,
            "min_ratings": args.min_ratings,
            "n_train":     n_train,
            "n_val":       n_val,
            "n_params":    n_params,
            "output_dim":  OUTPUT_DIM,
        })

        for epoch in range(1, args.epochs + 1):
            # Train
            mlp.train()
            train_loss = 0.0
            for x_batch, y_batch in train_loader:
                optimizer.zero_grad()
                pred = mlp(x_batch)
                loss = criterion(pred, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(x_batch)
            train_loss /= n_train

            # Validate
            mlp.eval()
            val_loss = 0.0
            with torch.no_grad():
                for x_batch, y_batch in val_loader:
                    pred      = mlp(x_batch)
                    val_loss += criterion(pred, y_batch).item() * len(x_batch)
            val_loss /= max(n_val, 1)

            scheduler.step()

            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss":   val_loss,
            }, step=epoch)

            if epoch % 10 == 0 or epoch == args.epochs or epoch == 1:
                logger.info(
                    "Epoch %3d/%d  train_loss=%.5f  val_loss=%.5f",
                    epoch, args.epochs, train_loss, val_loss,
                )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state    = {k: v.clone() for k, v in mlp.state_dict().items()}

        logger.info("Best val_loss: %.5f", best_val_loss)
        assert best_state is not None, "best_state must be set"
        mlp.load_state_dict(best_state)
        mlp.eval()

        # ── 6. Wrap + evaluate ─────────────────────────────────────────────────
        cs_model = ColdStartModel()
        cs_model.load_mlp(mlp)

        logger.info("Evaluating cold start vs popularity baseline...")
        eval_results = evaluate_cold_start(
            cs_model, pop, cb, val, id_maps, n_items,
            n_eval_users=args.n_eval_users,
        )

        # Log metrics (sanitize metric names to be MLflow-safe)
        for k, v in eval_results["cold_start"].items():
            safe_k = re.sub(r'[^A-Za-z0-9_\-./ ]', '_', k)
            mlflow.log_metric(f"cs_{safe_k}", v)
        for k, v in eval_results["popularity"].items():
            safe_k = re.sub(r'[^A-Za-z0-9_\-./ ]', '_', k)
            mlflow.log_metric(f"pop_{safe_k}", v)
        mlflow.log_metric("best_val_loss", best_val_loss)

        # ── 7. Qualitative check ───────────────────────────────────────────────
        qualitative_check(cs_model, cb, id_maps)

        # ── 8. Save ────────────────────────────────────────────────────────────
        ckpt_path = CKPT_DIR / "cold_start_mlp_v1.pt"
        cs_model.save(ckpt_path)
        mlflow.log_artifact(str(ckpt_path))

    elapsed = time.time() - total_start
    logger.info("Cold start training complete in %.1f min", elapsed / 60)
    logger.info("Checkpoint: %s", ckpt_path)
    logger.info("Run: python scripts/verify_phase5.py")


if __name__ == "__main__":
    main()