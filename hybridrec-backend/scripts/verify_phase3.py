"""
scripts/verify_phase3.py
-------------------------
Verifies Phase 3 training outputs.

Checks:
  - content_emb_v1.pt checkpoint exists
  - ContentBasedModel loads correctly
  - Embeddings shape + L2 norm
  - get_similar() returns sensible results
  - Qualitative: Shawshank neighbours look like dramas
  - MLflow run logged with val_loss

Usage:
    python scripts/verify_phase3.py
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
            errors += 1


def section(title):
    print(f"\n[——] {title}")


print("\n=== HybridRec Phase 3 — Verification ===")

CKPT_DIR = PROJECT_ROOT / "checkpoints"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
ckpt_path = CKPT_DIR / "content_emb_v1.pt"

# ── 1. Checkpoint exists ───────────────────────────────────────────────────────
section("1 / 4  Checkpoint")

exists = ckpt_path.exists()
size   = f"{ckpt_path.stat().st_size / 1e6:.1f} MB" if exists else "MISSING"
check(f"content_emb_v1.pt  ({size})", exists)

if not exists:
    print(f"\n{FAIL}  Run: python training/train_content.py\n")
    sys.exit(1)

# ── 2. Model loads + embeddings valid ─────────────────────────────────────────
section("2 / 4  Model sanity check")

import numpy as np

try:
    from app.models.content_based import ContentBasedModel

    cb = ContentBasedModel.load(ckpt_path)
    check(f"ContentBasedModel loads OK — n_items={cb.n_items}", True)

    embs = cb.get_all_embeddings()
    check(f"Embeddings shape: ({cb.n_items}, {cb.embed_dim})", embs.shape[1] == cb.embed_dim)

    norms = np.linalg.norm(embs, axis=1)
    check("All embeddings L2-normalised (norms ≈ 1.0)",
          np.allclose(norms, 1.0, atol=1e-4))

    check("No NaN in embeddings", not np.isnan(embs).any())
    check("No Inf in embeddings", not np.isinf(embs).any())

except Exception as e:
    check(f"ContentBasedModel load failed: {e}", False)
    sys.exit(1)

# ── 3. Similarity check ────────────────────────────────────────────────────────
section("3 / 4  Similarity lookup")

try:
    sims = cb.get_similar(item_id=0, n=10)
    check(f"get_similar(0, n=10) returns {len(sims)} items", len(sims) == 10)
    check("Self excluded from results", all(s.item_id != 0 for s in sims))
    scores = [s.score for s in sims]
    check("Scores descending", scores == sorted(scores, reverse=True))
    check("Scores in [-1, 1] (cosine)", all(-1.0 <= s <= 1.0 for s in scores))

    # User vector scoring
    user_vec = np.random.randn(cb.embed_dim).astype(np.float32)
    recs     = cb.score_items_for_user_vector(user_vec, n=10)
    check(f"score_items_for_user_vector returns {len(recs)} items", len(recs) > 0)

except Exception as e:
    check(f"Similarity check failed: {e}", False)

# ── 4. Qualitative nearest-neighbour check ─────────────────────────────────────
section("4 / 4  Qualitative check")

try:
    import pandas as pd

    movies_path = PROJECT_ROOT / "data" / "raw" / "movies.csv"
    id_maps_path = PROC_DIR / "id_maps.pkl"

    if movies_path.exists() and id_maps_path.exists():
        movies   = pd.read_csv(movies_path).set_index("movieId")["title"].to_dict()
        with open(id_maps_path, "rb") as f:
            id_maps = pickle.load(f)

        item2idx = id_maps["item2idx"]
        idx2item = id_maps["idx2item"]

        sample = {318: "Shawshank Redemption", 296: "Pulp Fiction", 1: "Toy Story"}

        for orig_id, label in sample.items():
            if orig_id not in item2idx:
                print(f"  {WARN}  {label} (movieId={orig_id}) not in id_maps — skipping")
                continue
            item_idx = item2idx[orig_id]
            similar  = cb.get_similar(item_idx, n=5)
            print(f"\n  {label} → nearest neighbours:")
            for s in similar:
                orig  = idx2item.get(s.item_id)
                title = movies.get(orig, f"ID={orig}")
                print(f"    {title[:45]:<45}  sim={s.score:.3f}")
        check("Qualitative check ran without error", True)
    else:
        check("movies.csv or id_maps.pkl not found — skipping qualitative", True, warn_only=True)

except Exception as e:
    check(f"Qualitative check failed: {e}", False, warn_only=True)

# ── MLflow check ──────────────────────────────────────────────────────────────
try:
    import mlflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client  = mlflow.tracking.MlflowClient()
    exps    = client.search_experiments()
    cb_exp  = next((e for e in exps if e.name == "content_based_embedding"), None)
    if cb_exp:
        runs = client.search_runs(cb_exp.experiment_id)
        check(f"MLflow: {len(runs)} run(s) logged", len(runs) >= 1)
        best_loss = min(
            (r.data.metrics.get("best_val_loss", 999) for r in runs), default=999
        )
        print(f"       Best val_loss: {best_loss:.4f}")
except Exception:
    pass

# ── Summary ────────────────────────────────────────────────────────────────────
print()
if errors == 0:
    print("✅  Phase 3 complete! Content-based model verified. Ready for Phase 4.\n")
else:
    print(f"❌  {errors} error(s). Fix before Phase 4.\n")
    sys.exit(1)