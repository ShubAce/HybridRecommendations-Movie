"""
training/train_hybrid.py
-------------------------
Trains both hybrid fusion strategies and logs to MLflow.

Strategy A — Weighted Blend:
    Grid search α ∈ {0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8} on val set.

Strategy B — Neural Fusion MLP:
    BPR loss, 20 epochs, Adam lr=1e-3.

Saves:
    checkpoints/hybrid_weighted_best.pkl   (best α)
    checkpoints/hybrid_neural_v1.pt        (trained MLP weights)

Usage:
    python training/train_hybrid.py
    python training/train_hybrid.py --epochs 5 --val-users-limit 500   # fast debug
"""

import argparse
import logging
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.models.collaborative import SVDModel
from app.models.content_based import ContentBasedModel
from app.models.hybrid import FusionMLP, NeuralHybridModel, WeightedHybridModel
from app.core.config import settings
from app.utils.metrics import evaluate_all_k

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_hybrid")

PROC_DIR   = PROJECT_ROOT / "data" / "processed"
CKPT_DIR   = PROJECT_ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
MLFLOW_URI = settings.mlflow_tracking_uri
EXPERIMENT = "hybrid_fusion"
EVAL_KS    = [5, 10, 20]


# ── Data helpers ──────────────────────────────────────────────────────────────

def load_data() -> Tuple:
    logger.info("Loading processed data...")
    train = pd.read_parquet(PROC_DIR / "train.parquet")
    val   = pd.read_parquet(PROC_DIR / "val.parquet")
    with open(PROC_DIR / "id_maps.pkl", "rb") as f:
        id_maps = pickle.load(f)
    n_users = len(id_maps["user2idx"])
    n_items = len(id_maps["item2idx"])
    logger.info("Train: %d  Val: %d  Users: %d  Items: %d",
                len(train), len(val), n_users, n_items)
    return train, val, id_maps, n_users, n_items


def build_ground_truth(val: pd.DataFrame, min_rating: float = 4.0) -> Dict[int, Set[int]]:
    return (
        val[val["rating"] >= min_rating]
        .groupby("userId")["movieId"]
        .apply(set)
        .to_dict()
    )


def build_seen_items(train: pd.DataFrame) -> Dict[int, Set[int]]:
    pos = train[train["label"] == 1] if "label" in train.columns else train
    return pos.groupby("userId")["movieId"].apply(set).to_dict()


def build_activity_maps(train: pd.DataFrame) -> Tuple[Dict, Dict]:
    pos = train[train["label"] == 1] if "label" in train.columns else train
    user_activity   = pos.groupby("userId").size().to_dict()
    item_popularity = pos.groupby("movieId").size().to_dict()
    return user_activity, item_popularity


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_model(
    model,
    val_users: List[int],
    ground_truth: Dict[int, Set[int]],
    seen_items: Dict[int, Set[int]],
    n_items: int,
    top_n: int = 20,
) -> Dict[str, float]:
    recommendations = {}
    for uid in val_users:
        if uid not in ground_truth:
            continue
        seen = seen_items.get(uid, set())
        recs = model.recommend(uid, n=top_n, seen_items=seen)
        recommendations[uid] = [r.item_id for r in recs]
    return evaluate_all_k(recommendations, ground_truth, ks=EVAL_KS, n_items=n_items)


# ── Strategy A: Weighted Blend grid search ────────────────────────────────────

def train_weighted(
    svd: SVDModel,
    cb:  ContentBasedModel,
    train: pd.DataFrame,
    val: pd.DataFrame,
    ground_truth: Dict,
    seen_items: Dict,
    n_items: int,
    alpha_grid: List[float],
    val_users_limit: int,
) -> Tuple[WeightedHybridModel, float]:

    logger.info("=" * 55)
    logger.info("Strategy A — Weighted Blend grid search")
    logger.info("Alpha grid: %s", alpha_grid)

    user_activity, item_popularity = build_activity_maps(train)
    val_users = sorted(ground_truth.keys())[:val_users_limit]
    gt_filtered = {u: v for u, v in ground_truth.items() if u in val_users}

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    best_ndcg  = -1.0
    best_alpha = 0.5
    best_model = None

    for alpha in alpha_grid:
        with mlflow.start_run(run_name=f"hybrid_weighted_a{int(alpha*10)}"):
            mlflow.set_tag("model_type", "hybrid_weighted")
            mlflow.log_param("alpha", alpha)
            mlflow.log_param("strategy", "weighted_blend")

            model = WeightedHybridModel(alpha=alpha)
            model.init(svd, cb, user_activity, item_popularity)

            metrics = evaluate_model(model, val_users, gt_filtered, seen_items, n_items)
            for k, v in metrics.items():
                mlflow.log_metric(k.replace("@", "_at_"), v)

            ndcg10 = metrics.get("ndcg@10", 0.0)
            logger.info(
                "  alpha=%.1f  NDCG@10=%.4f  Prec@10=%.4f  Cov@10=%.4f",
                alpha, ndcg10,
                metrics.get("precision@10", 0.0),
                metrics.get("coverage@10", 0.0),
            )

            if ndcg10 > best_ndcg:
                best_ndcg  = ndcg10
                best_alpha = alpha
                best_model = model

    logger.info("Best alpha=%.1f  NDCG@10=%.4f", best_alpha, best_ndcg)
    if best_model is None:
        raise RuntimeError(
            "train_weighted: no model was trained — alpha_grid is empty or all "
            "evaluations produced no valid NDCG score."
        )
    best_model.save(CKPT_DIR / "hybrid_weighted_best.pkl")
    return best_model, best_ndcg


# ── BPR Dataset ───────────────────────────────────────────────────────────────

class BPRDataset(Dataset):
    """
    Generates (user, pos_item, neg_item) triplets for BPR training.
    Pre-computes CF + CB scores for all triplets upfront.
    """

    def __init__(
        self,
        train: pd.DataFrame,
        svd: SVDModel,
        cb: ContentBasedModel,
        user_activity: Dict[int, int],
        item_popularity: Dict[int, int],
        n_triplets: int = 100_000,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        pos = train[train["label"] == 1] if "label" in train.columns else train
        user_items = pos.groupby("userId")["movieId"].apply(list).to_dict()
        n_items    = cb.n_items

        logger.info("Building BPR dataset (%d triplets)...", n_triplets)

        users     = list(user_items.keys())
        all_feats = []   # (n_triplets * 2, 4) — pos and neg features
        all_labels = []  # 1 for pos, 0 for neg

        cb_embs = cb.get_all_embeddings()   # (n_items, 128)
        if cb_embs is None:
            raise RuntimeError(
                "BPRDataset: ContentBasedModel has no pre-computed embeddings. "
                "Ensure build_embeddings() was called before saving the checkpoint."
            )

        # Cache score_all_items per user to avoid recomputing on every triplet.
        _cf_cache: dict = {}

        sampled = 0
        attempts = 0
        max_attempts = n_triplets * 10

        while sampled < n_triplets and attempts < max_attempts:
            attempts += 1
            uid      = int(rng.choice(users))
            pos_list = user_items[uid]
            if not pos_list:
                continue
            pos_item = int(rng.choice(pos_list))
            neg_item = int(rng.integers(0, n_items))
            if neg_item in set(pos_list):
                continue

            # Get CF scores — cached per user so we only call score_all_items once.
            if uid not in _cf_cache:
                _cf_cache[uid] = svd.score_all_items(uid)
            cf_all = _cf_cache[uid]
            pos_inner = svd._inner_iid(pos_item)
            neg_inner = svd._inner_iid(neg_item)
            if pos_inner is None or neg_inner is None:
                continue
            cf_pos = float(cf_all[pos_inner])
            cf_neg = float(cf_all[neg_inner])

            # Get CB scores via user vector
            user_vec = svd.get_user_vector(uid)
            if user_vec is None:
                continue
            uv_norm = user_vec / (np.linalg.norm(user_vec) + 1e-8)

            if pos_item < len(cb_embs) and neg_item < len(cb_embs):
                cb_pos = float((cb_embs[pos_item] @ uv_norm + 1.0) / 2.0)
                cb_neg = float((cb_embs[neg_item] @ uv_norm + 1.0) / 2.0)
            else:
                continue

            # Activity / popularity bins
            u_act   = user_activity.get(uid, 0)
            u_bin   = NeuralHybridModel._bin(u_act,   NeuralHybridModel._ACTIVITY_BINS)
            p_pop   = item_popularity.get(pos_item, 0)
            n_pop   = item_popularity.get(neg_item, 0)
            p_i_bin = NeuralHybridModel._bin(p_pop, NeuralHybridModel._POPULARITY_BINS)
            n_i_bin = NeuralHybridModel._bin(n_pop, NeuralHybridModel._POPULARITY_BINS)

            all_feats.append([cf_pos, cb_pos, u_bin, p_i_bin])   # positive
            all_feats.append([cf_neg, cb_neg, u_bin, n_i_bin])   # negative
            sampled += 1

        logger.info("BPR dataset: %d triplets built (%d attempts)", sampled, attempts)
        self.features = torch.tensor(all_feats, dtype=torch.float32)  # (2T, 4)
        self.n_triplets = sampled

    def __len__(self):
        return self.n_triplets

    def __getitem__(self, idx):
        pos_feat = self.features[idx * 2]
        neg_feat = self.features[idx * 2 + 1]
        return pos_feat, neg_feat


# ── BPR loss ──────────────────────────────────────────────────────────────────

def bpr_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    """
    Bayesian Personalised Ranking loss.
    Maximises P(pos > neg) = sigmoid(pos_score - neg_score).
    """
    return -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8).mean()


# ── Strategy B: Neural Fusion training ────────────────────────────────────────

def train_neural(
    svd: SVDModel,
    cb:  ContentBasedModel,
    train: pd.DataFrame,
    val: pd.DataFrame,
    ground_truth: Dict,
    seen_items: Dict,
    n_items: int,
    epochs: int,
    lr: float,
    batch_size: int,
    n_triplets: int,
    val_users_limit: int,
) -> NeuralHybridModel:

    logger.info("=" * 55)
    logger.info("Strategy B — Neural Fusion MLP (BPR, %d epochs)", epochs)

    user_activity, item_popularity = build_activity_maps(train)
    val_users = sorted(ground_truth.keys())[:val_users_limit]
    gt_filtered = {u: v for u, v in ground_truth.items() if u in val_users}

    # Build BPR dataset
    dataset = BPRDataset(
        train, svd, cb, user_activity, item_popularity,
        n_triplets=n_triplets, seed=42,
    )
    loader = DataLoader(dataset, batch_size=batch_size,
                        shuffle=True, num_workers=0)

    mlp       = FusionMLP()
    optimizer = torch.optim.Adam(mlp.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    best_ndcg  = -1.0
    best_state = None

    with mlflow.start_run(run_name="hybrid_neural_v1"):
        mlflow.set_tag("model_type", "hybrid_neural")
        mlflow.log_params({
            "strategy":   "neural_fusion",
            "epochs":     epochs,
            "lr":         lr,
            "batch_size": batch_size,
            "n_triplets": n_triplets,
        })

        for epoch in range(1, epochs + 1):
            mlp.train()
            epoch_loss = 0.0
            t0 = time.time()

            for pos_feat, neg_feat in loader:
                optimizer.zero_grad()
                pos_scores = mlp(pos_feat).squeeze(1)
                neg_scores = mlp(neg_feat).squeeze(1)
                loss = bpr_loss(pos_scores, neg_scores)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(pos_feat)

            scheduler.step()
            avg_loss = epoch_loss / max(len(dataset), 1)

            # Evaluate every 5 epochs (expensive)
            if epoch % 5 == 0 or epoch == epochs:
                hybrid = NeuralHybridModel()
                hybrid.init(svd, cb, user_activity, item_popularity, mlp=mlp)
                metrics = evaluate_model(
                    hybrid, val_users, gt_filtered, seen_items, n_items
                )
                ndcg10 = metrics.get("ndcg@10", 0.0)
                for k, v in metrics.items():
                    mlflow.log_metric(k.replace("@", "_at_"), v, step=epoch)
                logger.info(
                    "Epoch %3d/%d  loss=%.4f  NDCG@10=%.4f  (%.1fs)",
                    epoch, epochs, avg_loss, ndcg10, time.time() - t0,
                )
                if ndcg10 > best_ndcg:
                    best_ndcg  = ndcg10
                    best_state = {k: v.clone() for k, v in mlp.state_dict().items()}
                    logger.info("  ↳ New best NDCG@10=%.4f", best_ndcg)
            else:
                mlflow.log_metric("bpr_loss", avg_loss, step=epoch)
                logger.info(
                    "Epoch %3d/%d  loss=%.4f  (%.1fs)",
                    epoch, epochs, avg_loss, time.time() - t0,
                )

        # Restore best
        if best_state:
            mlp.load_state_dict(best_state)

        ckpt_path = CKPT_DIR / "hybrid_neural_v1.pt"
        best_model = NeuralHybridModel()
        best_model.init(svd, cb, user_activity, item_popularity, mlp=mlp)
        best_model.save(ckpt_path)
        mlflow.log_artifact(str(ckpt_path))
        mlflow.log_metric("best_ndcg_at_10", best_ndcg)

    logger.info("Neural fusion done — best NDCG@10=%.4f", best_ndcg)
    return best_model


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--alpha-grid", nargs="+", type=float,
                   default=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    p.add_argument("--epochs",          type=int,   default=20)
    p.add_argument("--lr",              type=float, default=1e-3)
    p.add_argument("--batch-size",      type=int,   default=256)
    p.add_argument("--n-triplets",      type=int,   default=50_000)
    p.add_argument("--val-users-limit", type=int,   default=1000)
    p.add_argument("--skip-neural",     action="store_true")
    return p.parse_args()


def main():
    args  = parse_args()
    start = time.time()

    logger.info("HybridRec — Hybrid Fusion Training")

    # ── Load data ──────────────────────────────────────────────────────────────
    train, val, id_maps, n_users, n_items = load_data()
    ground_truth = build_ground_truth(val)
    seen_items   = build_seen_items(train)

    gt_limited = dict(list(ground_truth.items())[:args.val_users_limit])

    # ── Load pre-trained models ────────────────────────────────────────────────
    logger.info("Loading SVD checkpoint...")
    svd_path = CKPT_DIR / "cf_svd_128.pkl"
    if not svd_path.exists():
        logger.error("SVD checkpoint not found. Run training/train_cf.py first.")
        sys.exit(1)
    svd = SVDModel.load(svd_path)

    logger.info("Loading Content-Based checkpoint...")
    cb_path = CKPT_DIR / "content_emb_v1.pt"
    if not cb_path.exists():
        logger.error("Content-based checkpoint not found. Run training/train_content.py first.")
        sys.exit(1)
    cb = ContentBasedModel.load(cb_path)

    # ── Strategy A ────────────────────────────────────────────────────────────
    best_weighted, weighted_ndcg = train_weighted(
        svd, cb, train, val, gt_limited, seen_items, n_items,
        alpha_grid=args.alpha_grid,
        val_users_limit=args.val_users_limit,
    )

    # ── Strategy B ────────────────────────────────────────────────────────────
    if not args.skip_neural:
        best_neural = train_neural(
            svd, cb, train, val, gt_limited, seen_items, n_items,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            n_triplets=args.n_triplets,
            val_users_limit=args.val_users_limit,
        )
    else:
        logger.info("Skipping neural fusion (--skip-neural)")

    # ── Summary ────────────────────────────────────────────────────────────────
    elapsed = time.time() - start
    logger.info("=" * 55)
    logger.info("Phase 4 complete in %.1f min", elapsed / 60)
    logger.info("Checkpoints:")
    for ckpt in sorted(CKPT_DIR.glob("hybrid_*")):
        logger.info("  %-40s  %.1f MB", ckpt.name, ckpt.stat().st_size / 1e6)
    logger.info("Run: python scripts/verify_phase4.py")


if __name__ == "__main__":
    main()