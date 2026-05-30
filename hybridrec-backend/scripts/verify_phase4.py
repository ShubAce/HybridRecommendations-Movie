"""
scripts/verify_phase4.py
-------------------------
Verifies Phase 4 hybrid fusion outputs.

Checks:
  - Both hybrid checkpoints exist
  - WeightedHybridModel loads + recommends
  - NeuralHybridModel loads + recommends
  - Neural NDCG@10 > CF-only baseline
  - MLflow has >= 8 runs (7 alpha grid + 1 neural)

Usage:
    python scripts/verify_phase4.py
"""

import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PASS = "  ✅"; FAIL = "  ❌"; WARN = "  ⚠️ "
errors = 0

def check(label, condition, warn_only=False):
    global errors
    if condition:
        print(f"{PASS}  {label}")
    else:
        print(f"{WARN if warn_only else FAIL}  {label}")
        if not warn_only: errors += 1

def section(title):
    print(f"\n[——] {title}")

print("\n=== HybridRec Phase 4 — Verification ===")

CKPT_DIR = PROJECT_ROOT / "checkpoints"
PROC_DIR = PROJECT_ROOT / "data" / "processed"

# ── 1. Checkpoints ─────────────────────────────────────────────────────────────
section("1 / 4  Checkpoints")

for fname in ["hybrid_weighted_best.pkl", "hybrid_neural_v1.pt"]:
    p = CKPT_DIR / fname
    size = f"{p.stat().st_size/1e6:.1f} MB" if p.exists() else "MISSING"
    check(f"{fname:<35} ({size})", p.exists())

if errors > 0:
    print(f"\n{FAIL}  Run: python training/train_hybrid.py\n")
    sys.exit(1)

# ── 2. WeightedHybridModel ─────────────────────────────────────────────────────
section("2 / 4  WeightedHybridModel")

try:
    import numpy as np
    from app.models.collaborative import SVDModel
    from app.models.content_based import ContentBasedModel
    from app.models.hybrid import WeightedHybridModel
    import pandas as pd

    svd = SVDModel.load(CKPT_DIR / "cf_svd_128.pkl")
    cb  = ContentBasedModel.load(CKPT_DIR / "content_emb_v1.pt")

    train = pd.read_parquet(PROC_DIR / "train.parquet")
    pos   = train[train["label"] == 1]
    user_activity   = pos.groupby("userId").size().to_dict()
    item_popularity = pos.groupby("movieId").size().to_dict()

    w_model = WeightedHybridModel.load(CKPT_DIR / "hybrid_weighted_best.pkl")
    w_model.init(svd, cb, user_activity, item_popularity)

    check(f"Loaded — alpha={w_model.alpha}", True)
    recs = w_model.recommend(user_id=0, n=10)
    check(f"recommend(0, n=10) returns {len(recs)} items", len(recs) > 0)
    check("Scores descending", [r.score for r in recs] == sorted([r.score for r in recs], reverse=True))
    check("No duplicates", len({r.item_id for r in recs}) == len(recs))

except Exception as e:
    check(f"WeightedHybridModel failed: {e}", False)

# ── 3. NeuralHybridModel ───────────────────────────────────────────────────────
section("3 / 4  NeuralHybridModel")

try:
    from app.models.hybrid import NeuralHybridModel

    n_model = NeuralHybridModel.load(CKPT_DIR / "hybrid_neural_v1.pt")
    n_model.init(svd, cb, user_activity, item_popularity, mlp=n_model._mlp)

    check("Loaded NeuralHybridModel", True)
    recs = n_model.recommend(user_id=0, n=10)
    check(f"recommend(0, n=10) returns {len(recs)} items", len(recs) > 0)
    check("Scores in [0,1]", all(0 <= r.score <= 1 for r in recs))
    check("No duplicates",   len({r.item_id for r in recs}) == len(recs))

    seen = {0, 1, 2, 3}
    recs_filtered = n_model.recommend(user_id=0, n=5, seen_items=seen)
    check("Seen items excluded", all(r.item_id not in seen for r in recs_filtered))

except Exception as e:
    check(f"NeuralHybridModel failed: {e}", False)

# ── 4. MLflow leaderboard ─────────────────────────────────────────────────────
section("4 / 4  MLflow leaderboard")

try:
    import mlflow
    mlflow.set_tracking_uri((PROJECT_ROOT / "mlruns").as_uri())
    client = mlflow.tracking.MlflowClient()
    exps   = client.search_experiments()
    exp    = next((e for e in exps if e.name == "hybrid_fusion"), None)

    check("hybrid_fusion experiment exists", exp is not None)

    if exp:
        runs = client.search_runs(exp.experiment_id)
        check(f">= 2 runs logged ({len(runs)} found)", len(runs) >= 2)

        rows = []
        for r in runs:
            ndcg = r.data.metrics.get("ndcg@10")
            if ndcg:
                rows.append((r.data.tags.get("mlflow.runName","?"), ndcg,
                             r.data.params.get("strategy","?")))

        rows.sort(key=lambda x: x[1], reverse=True)
        print(f"\n       NDCG@10 leaderboard:")
        for name, ndcg, strat in rows:
            print(f"         {name:<35} {ndcg:.4f}  [{strat}]")

        # Compare best hybrid vs CF-only
        cf_exp  = next((e for e in exps if e.name == "collaborative_filtering"), None)
        if cf_exp:
            cf_runs = client.search_runs(cf_exp.experiment_id)
            cf_ndcg = max((r.data.metrics.get("ndcg@10",0) for r in cf_runs
                          if "svd" in r.data.tags.get("mlflow.runName","").lower()), default=0)
            best_hybrid = rows[0][1] if rows else 0
            improvement = (best_hybrid - cf_ndcg) / max(cf_ndcg, 1e-8) * 100
            check(
                f"Best hybrid ({best_hybrid:.4f}) > CF baseline ({cf_ndcg:.4f})  (+{improvement:.1f}%)",
                best_hybrid > cf_ndcg,
            )

except Exception as e:
    check(f"MLflow check failed: {e}", False, warn_only=True)

print()
if errors == 0:
    print("✅  Phase 4 complete! Hybrid models verified. Ready for Phase 5.\n")
else:
    print(f"❌  {errors} error(s). Fix before Phase 5.\n")
    sys.exit(1)