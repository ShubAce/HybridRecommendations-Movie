"""
training/train_content.py
--------------------------
Trains the content-based item embedding model (Phase 3).

Pipeline:
  1. Load item_features.parquet  (n_items × 1149)
  2. Build contrastive training pairs (pos: >=3 shared genres, neg: 0 shared)
  3. Train ItemEmbeddingMLP with ContrastiveLoss for 30 epochs
  4. Pre-compute all item embeddings
  5. Save checkpoint → checkpoints/content_emb_v1.pt
  6. Log everything to MLflow

Usage (from hybridrec-backend/):
    python training/train_content.py

    # Faster debug run:
    python training/train_content.py --epochs 5 --max-pairs 50000

    # GPU:
    python training/train_content.py --device cuda
"""

import argparse
import logging
import pickle
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.models.content_based import (
    ContentBasedModel,
    ContrastiveLoss,
    ItemEmbeddingMLP,
    PairDataset,
    build_training_pairs,
)
from app.utils.metrics import evaluate_all_k

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_content")

PROC_DIR   = PROJECT_ROOT / "data" / "processed"
CKPT_DIR   = PROJECT_ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_URI  = "sqlite:///mlflow.db"
EXPERIMENT  = "content_based_embedding"

GENRE_COLS = [
    "genre_Action", "genre_Adventure", "genre_Animation", "genre_Children",
    "genre_Comedy", "genre_Crime", "genre_Documentary", "genre_Drama",
    "genre_Fantasy", "genre_Film-Noir", "genre_Horror", "genre_IMAX",
    "genre_Musical", "genre_Mystery", "genre_Romance", "genre_Sci-Fi",
    "genre_Thriller", "genre_War", "genre_Western", "genre_(no genres listed)",
]


def _mlflow_metric_name(name: str) -> str:
    return name.replace("@", "_at_")


# ── Training loop ─────────────────────────────────────────────────────────────

def train_one_epoch(
    model: ItemEmbeddingMLP,
    loader: DataLoader,
    criterion: ContrastiveLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for feat_a, feat_b, labels in loader:
        feat_a  = feat_a.to(device)
        feat_b  = feat_b.to(device)
        labels  = labels.to(device)

        optimizer.zero_grad()
        emb_a = model(feat_a)
        emb_b = model(feat_b)
        loss  = criterion(emb_a, emb_b, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)

    return total_loss / len(loader.dataset)  # type: ignore


@torch.no_grad()
def eval_one_epoch(
    model: ItemEmbeddingMLP,
    loader: DataLoader,
    criterion: ContrastiveLoss,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    for feat_a, feat_b, labels in loader:
        feat_a  = feat_a.to(device)
        feat_b  = feat_b.to(device)
        labels  = labels.to(device)
        emb_a   = model(feat_a)
        emb_b   = model(feat_b)
        loss    = criterion(emb_a, emb_b, labels)
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.dataset)  # type: ignore


# ── Recommendation evaluation ─────────────────────────────────────────────────

def evaluate_retrieval(
    cb_model: ContentBasedModel,
    val: pd.DataFrame,
    seen_items: dict,
    n_items: int,
    val_users_limit: int = 1000,
) -> dict:
    """
    Evaluate content-based model on val set using CF user vectors as proxy.
    Since content-based model needs a user vector, we use the mean embedding
    of items the user has rated highly as a pseudo user vector.
    """
    from app.models.collaborative import SVDModel
    svd_path = CKPT_DIR / "cf_svd_128.pkl"
    if not svd_path.exists():
        logger.warning("SVD checkpoint not found — skipping retrieval eval.")
        return {}

    svd = SVDModel.load(svd_path)
    ground_truth = (
        val[val["rating"] >= 4.0]
        .groupby("userId")["movieId"]
        .apply(set)
        .to_dict()
    )

    val_users = sorted(ground_truth.keys())[:val_users_limit]
    recommendations = {}

    for uid in val_users:
        user_vec = svd.get_user_vector(uid)
        if user_vec is None:
            continue
        seen = seen_items.get(uid, set())
        recs = cb_model.score_items_for_user_vector(user_vec, seen_items=seen, n=20)
        recommendations[uid] = [r.item_id for r in recs]

    gt_filtered = {u: v for u, v in ground_truth.items() if u in recommendations}
    return evaluate_all_k(recommendations, gt_filtered, ks=[5, 10, 20], n_items=n_items)


# ── Sanity check: nearest neighbours ─────────────────────────────────────────

def qualitative_check(cb_model: ContentBasedModel, id_maps: dict) -> None:
    """
    Print top-5 similar items for a few well-known MovieLens movies.
    Requires idx2item and item2idx maps to look up original movie IDs.
    """
    import pandas as pd
    movies_path = PROJECT_ROOT / "data" / "raw" / "movies.csv"
    if not movies_path.exists():
        return

    movies = pd.read_csv(movies_path).set_index("movieId")["title"].to_dict()
    item2idx = id_maps["item2idx"]
    idx2item = id_maps["idx2item"]

    # Well-known movie IDs in MovieLens
    sample = {
        318:  "Shawshank Redemption",
        296:  "Pulp Fiction",
        1:    "Toy Story",
        2571: "Matrix, The",
    }

    logger.info("\n  ── Qualitative nearest-neighbour check ──")
    for orig_id, label in sample.items():
        if orig_id not in item2idx:
            continue
        item_idx = item2idx[orig_id]
        similar  = cb_model.get_similar(item_idx, n=5)
        neighbor_titles = []
        for s in similar:
            orig = idx2item.get(s.item_id)
            title = movies.get(orig, f"ID={orig}") if orig else "?"
            neighbor_titles.append(f"{title[:35]} ({s.score:.3f})")
        logger.info("  %s →", label)
        for t in neighbor_titles:
            logger.info("      %s", t)


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train content-based embedding model")
    p.add_argument("--epochs",    type=int,   default=30,       help="Training epochs")
    p.add_argument("--lr",        type=float, default=1e-3,     help="Learning rate")
    p.add_argument("--batch-size",type=int,   default=512,      help="Batch size")
    p.add_argument("--margin",    type=float, default=1.0,      help="Contrastive loss margin")
    p.add_argument("--max-pairs", type=int,   default=500_000,  help="Max training pairs")
    p.add_argument("--neg-ratio", type=int,   default=3,        help="Negative pairs per positive")
    p.add_argument("--device",    type=str,   default="auto",   help="auto, cpu, or cuda")
    p.add_argument("--val-split", type=float, default=0.1,      help="Fraction of pairs for val")
    p.add_argument("--val-users-limit", type=int, default=500,  help="Users for retrieval eval")
    return p.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    requested = device_arg.strip().lower()

    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"

    if requested == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        logger.warning(
            "CUDA was requested, but this PyTorch build cannot use the GPU. "
            "Falling back to CPU. Install a CUDA-enabled torch wheel to train on your RTX 4050."
        )
        return torch.device("cpu")

    return torch.device("cpu")


def main():
    args   = parse_args()
    device = resolve_device(args.device)
    total_start = time.time()

    logger.info("HybridRec — Content-Based Embedding Training")
    logger.info("Device: %s | Epochs: %d | LR: %.4f | Max pairs: %d",
                device, args.epochs, args.lr, args.max_pairs)

    # ── 1. Load item features ──────────────────────────────────────────────────
    logger.info("Loading item_features.parquet...")
    item_features_df = pd.read_parquet(PROC_DIR / "item_features.parquet")
    item_features    = item_features_df.to_numpy(dtype=np.float32)
    n_items, feat_dim = item_features.shape
    logger.info("Item features: %d items × %d dims", n_items, feat_dim)

    with open(PROC_DIR / "id_maps.pkl", "rb") as f:
        id_maps = pickle.load(f)

    # ── 2. Load val + seen_items for retrieval eval ────────────────────────────
    val        = pd.read_parquet(PROC_DIR / "val.parquet")
    train_df   = pd.read_parquet(PROC_DIR / "train.parquet")
    pos_train  = train_df[train_df["label"] == 1]
    seen_items = pos_train.groupby("userId")["movieId"].apply(set).to_dict()

    # ── 3. Build contrastive pairs ─────────────────────────────────────────────
    logger.info("Building contrastive training pairs...")
    pairs = build_training_pairs(
        item_features=item_features,  # type: ignore
        genre_cols=GENRE_COLS,
        min_shared=3,
        neg_ratio=args.neg_ratio,
        max_pairs=args.max_pairs,
        seed=42,
    )

    # ── 4. Train/val split ─────────────────────────────────────────────────────
    full_dataset = PairDataset(item_features, pairs)  # type: ignore
    n_val   = int(len(full_dataset) * args.val_split)
    n_train = len(full_dataset) - n_val
    train_ds, val_ds = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=0, pin_memory=False)

    logger.info("Pairs — train: %d  val: %d", n_train, n_val)

    # ── 5. Model, loss, optimiser ─────────────────────────────────────────────
    mlp       = ItemEmbeddingMLP(input_dim=feat_dim, embed_dim=128).to(device)
    criterion = ContrastiveLoss(margin=args.margin)
    optimizer = torch.optim.Adam(mlp.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    n_params = sum(p.numel() for p in mlp.parameters() if p.requires_grad)
    logger.info("Model parameters: %d", n_params)

    # ── 6. Training loop with MLflow ──────────────────────────────────────────
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    best_val_loss = float("inf")
    best_state    = None

    with mlflow.start_run(run_name="content_emb_v1"):
        mlflow.set_tag("model_type", "content_based_mlp")
        mlflow.log_params({
            "epochs":    args.epochs,
            "lr":        args.lr,
            "batch_size":args.batch_size,
            "margin":    args.margin,
            "max_pairs": args.max_pairs,
            "neg_ratio": args.neg_ratio,
            "n_params":  n_params,
            "feat_dim":  feat_dim,
            "embed_dim": 128,
        })

        for epoch in range(1, args.epochs + 1):
            t0         = time.time()
            train_loss = train_one_epoch(mlp, train_loader, criterion, optimizer, device)
            val_loss   = eval_one_epoch(mlp,  val_loader,   criterion, device)
            scheduler.step()
            elapsed    = time.time() - t0

            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss":   val_loss,
                "lr":         scheduler.get_last_lr()[0],
            }, step=epoch)

            logger.info(
                "Epoch %3d/%d  train_loss=%.4f  val_loss=%.4f  (%.1fs)",
                epoch, args.epochs, train_loss, val_loss, elapsed,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state    = {k: v.clone() for k, v in mlp.state_dict().items()}
                logger.info("  ↳ New best val_loss=%.4f — checkpoint saved", best_val_loss)

        # ── 7. Restore best weights + build embeddings ─────────────────────────
        logger.info("Restoring best weights (val_loss=%.4f)...", best_val_loss)
        assert best_state is not None, "No training epochs completed successfully"
        mlp.load_state_dict(best_state)
        mlp.eval()

        logger.info("Pre-computing item embeddings for all %d items...", n_items)
        cb_model = ContentBasedModel()
        cb_model._mlp = mlp
        cb_model.build_embeddings(item_features, device=args.device, batch_size=2048)  # type: ignore

        # ── 8. Retrieval evaluation ────────────────────────────────────────────
        logger.info("Running retrieval evaluation on val set...")
        retrieval_metrics = evaluate_retrieval(
            cb_model, val, seen_items, n_items,
            val_users_limit=args.val_users_limit,
        )
        if retrieval_metrics:
            for k, v in retrieval_metrics.items():
                mlflow.log_metric(f"retrieval_{_mlflow_metric_name(k)}", v)
                logger.info("  %-30s  %.4f", k, v)

        # ── 9. Qualitative nearest-neighbour check ─────────────────────────────
        qualitative_check(cb_model, id_maps)

        # ── 10. Save checkpoint ────────────────────────────────────────────────
        ckpt_path = CKPT_DIR / "content_emb_v1.pt"
        cb_model.save(ckpt_path)
        mlflow.log_artifact(str(ckpt_path))
        mlflow.log_metric("best_val_loss", best_val_loss)

    elapsed_total = time.time() - total_start
    logger.info("Training complete in %.1f min", elapsed_total / 60)
    logger.info("Checkpoint: %s  (%.1f MB)",
                ckpt_path, ckpt_path.stat().st_size / 1e6)
    logger.info("Run: python scripts/verify_phase3.py")


if __name__ == "__main__":
    main()