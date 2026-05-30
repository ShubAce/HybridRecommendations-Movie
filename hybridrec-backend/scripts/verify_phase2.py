"""
scripts/verify_phase2.py
-------------------------
Verifies Phase 2 training outputs.

Checks:
  - All CF checkpoints exist
  - SVDModel loads and produces valid recommendations
  - ALSModel loads (if checkpoint present)
  - MLflow experiment has >= 3 runs logged
  - NDCG@10 > popularity baseline (basic sanity)

Usage:
    python scripts/verify_phase2.py
"""

import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PASS = "  ✅"
FAIL = "  ❌"
WARN = "  ⚠️ "
errors = 0


def check(label, condition, warn_only=False):
    global errors
    if condition:
        print(f"{PASS}  {label}")
    else:
        print(f"{WARN if warn_only else FAIL}  {label}")
        if not warn_only:
            v = run.data.metrics.get("ndcg_at_10")


def section(title):
    print(f"\n[——] {title}")


print("\n=== HybridRec Phase 2 — Verification ===")

CKPT_DIR = PROJECT_ROOT / "checkpoints"
PROC_DIR = PROJECT_ROOT / "data" / "processed"

# ── 1. Checkpoint files ────────────────────────────────────────────────────────
section("1 / 4  Checkpoint files")

checkpoints = {
    "cf_svd_128.pkl":         CKPT_DIR / "cf_svd_128.pkl",
    "popularity_baseline.pkl": CKPT_DIR / "popularity_baseline.pkl",
}
als_path = CKPT_DIR / "cf_als_128.pkl"

for name, path in checkpoints.items():
    exists = path.exists()
    size = f"{path.stat().st_size / 1e6:.1f} MB" if exists else "MISSING"
    check(f"{name:<35} ({size})", exists)

check("cf_als_128.pkl present (optional)", als_path.exists(), warn_only=True)

if errors > 0:
    print(f"\n{FAIL}  Checkpoints missing. Run: python training/train_cf.py\n")
    sys.exit(1)

# ── 2. SVD model loads and recommends ─────────────────────────────────────────
section("2 / 4  SVD model sanity check")

try:
    from app.models.collaborative import SVDModel, PopularityModel

    svd = SVDModel.load(CKPT_DIR / "cf_svd_128.pkl")
    check(f"SVDModel loads OK (factors={svd.n_factors}, users={svd.n_users}, items={svd.n_items})", True)

    recs = svd.recommend(user_id=0, n=10)
    check(f"recommend(user_id=0, n=10) returns {len(recs)} items", len(recs) > 0)
    check("All scores in [0, 1]", all(0.0 <= r.score <= 1.0 for r in recs))
    check("No duplicate item IDs", len({r.item_id for r in recs}) == len(recs))

    scores_all = svd.score_all_items(0)
    check(f"score_all_items shape = (n_items,) = ({len(scores_all)},)",
          len(scores_all) == svd.n_items)

    user_vec = svd.get_user_vector(0)
    check(f"get_user_vector shape = ({svd.n_factors},)",
          user_vec is not None and user_vec.shape == (svd.n_factors,))

except Exception as e:
    check(f"SVDModel load/inference failed: {e}", False)

# ── 3. ALS model loads (if present) ───────────────────────────────────────────
section("3 / 4  ALS model check (optional)")

if als_path.exists():
    try:
        from app.models.collaborative import ALSModel
        als = ALSModel.load(als_path)
        recs = als.recommend(user_id=0, n=10)
        check(f"ALSModel loads OK (factors={als.factors})", True)
        check(f"recommend returns {len(recs)} items", len(recs) > 0)
    except Exception as e:
        check(f"ALSModel load failed: {e}", False, warn_only=True)
else:
    print(f"{WARN}  cf_als_128.pkl not found — skipped (run without --skip-als to train)")

# ── 4. MLflow runs ────────────────────────────────────────────────────────────
section("4 / 4  MLflow experiment")

try:
    import mlflow
    mlflow.set_tracking_uri((PROJECT_ROOT / "mlruns").resolve().as_uri())
    client = mlflow.tracking.MlflowClient()

    experiments = client.search_experiments()
    cf_exp = next((e for e in experiments if e.name == "collaborative_filtering"), None)

    check("'collaborative_filtering' experiment exists", cf_exp is not None)
    if cf_exp:
        runs = client.search_runs(cf_exp.experiment_id)
        check(f"≥ 3 runs logged ({len(runs)} found)", len(runs) >= 3)

        # Find best NDCG@10
        ndcg_values = []
        for run in runs:
            v = run.data.metrics.get("ndcg@10")
            if v is not None:
                ndcg_values.append((run.data.tags.get("mlflow.runName", "?"), v))

        if ndcg_values:
            ndcg_values.sort(key=lambda x: x[1], reverse=True)
            print(f"\n       NDCG@10 leaderboard:")
            for name, score in ndcg_values:
                print(f"         {name:<30} {score:.4f}")
            best_svd_ndcg = max(
                (v for n, v in ndcg_values if "svd" in n.lower()), default=0
            )
            pop_ndcg = next(
                (v for n, v in ndcg_values if "popularity" in n.lower()), 0
            )
            check(
                f"Best SVD NDCG@10 ({best_svd_ndcg:.4f}) > Popularity NDCG@10 ({pop_ndcg:.4f})",
                best_svd_ndcg > pop_ndcg,
            )
except Exception as e:
    check(f"MLflow check failed: {e}", False, warn_only=True)

# ── Summary ────────────────────────────────────────────────────────────────────
print()
if errors == 0:
    print("✅  Phase 2 complete! All models trained and verified. Ready for Phase 3.\n")
else:
    print(f"❌  {errors} error(s). Fix before Phase 3.\n")
    sys.exit(1)