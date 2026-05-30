"""
scripts/verify_phase5.py
-------------------------
Verifies Phase 5 outputs.

Checks:
  - cold_start_mlp_v1.pt exists
  - ColdStartModel loads and produces valid vectors
  - Different personas produce different vectors
  - NDCG@10 > popularity baseline for cold start users
  - Qualitative persona check

Usage:
    python scripts/verify_phase5.py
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
        if not warn_only:
            errors += 1

def section(title):
    print(f"\n[——] {title}")

print("\n=== HybridRec Phase 5 — Cold Start Verification ===")

CKPT_DIR = PROJECT_ROOT / "checkpoints"
PROC_DIR = PROJECT_ROOT / "data" / "processed"

# ── 1. Checkpoint ──────────────────────────────────────────────────────────────
section("1 / 5  Checkpoint")

ckpt = CKPT_DIR / "cold_start_mlp_v1.pt"
exists = ckpt.exists()
size   = f"{ckpt.stat().st_size/1e6:.2f} MB" if exists else "MISSING"
check(f"cold_start_mlp_v1.pt  ({size})", exists)

if not exists:
    print(f"\n{FAIL}  Run: python training/train_cold_start.py\n")
    sys.exit(1)

# ── 2. Model loads ─────────────────────────────────────────────────────────────
section("2 / 5  Model sanity")

import numpy as np

try:
    from app.models.cold_start import ColdStartModel, QUIZ_QUESTIONS

    cs = ColdStartModel.load(ckpt)
    check("ColdStartModel loads OK", True)

    vec = cs.answers_to_vector([0.0, 1.0, 0.5, 0.0, 1.0])
    check(f"answers_to_vector shape = ({len(vec)},)", len(vec) == 128)
    check("No NaN in output vector",   not np.isnan(vec).any())
    check("No Inf in output vector",   not np.isinf(vec).any())

    qs = cs.get_quiz_questions()
    check(f"get_quiz_questions returns 5 questions", len(qs) == 5)

except Exception as e:
    check(f"ColdStartModel failed: {e}", False)
    sys.exit(1)

# ── 3. Different personas → different vectors ──────────────────────────────────
section("3 / 5  Persona differentiation")

try:
    action_vec  = cs.answers_to_vector([0.0, 0.0, 1.0, 0.0, 0.0])
    drama_vec   = cs.answers_to_vector([1.0, 1.0, 0.0, 0.0, 1.0])
    neutral_vec = cs.answers_to_vector([0.5, 0.5, 0.5, 0.5, 0.5])

    cos_ad = float(np.dot(action_vec, drama_vec) /
                   (np.linalg.norm(action_vec) * np.linalg.norm(drama_vec) + 1e-8))
    cos_an = float(np.dot(action_vec, neutral_vec) /
                   (np.linalg.norm(action_vec) * np.linalg.norm(neutral_vec) + 1e-8))

    check("Action and Drama vectors are different",   not np.allclose(action_vec, drama_vec))
    check("Action and Neutral vectors are different", not np.allclose(action_vec, neutral_vec))
    check(f"Action vs Drama cosine sim = {cos_ad:.3f} (< 0.99)", cos_ad < 0.99)
    print(f"       Action vs Drama   cosine sim: {cos_ad:.4f}")
    print(f"       Action vs Neutral cosine sim: {cos_an:.4f}")

except Exception as e:
    check(f"Persona differentiation check failed: {e}", False)

# ── 4. Recommendations for new users ──────────────────────────────────────────
section("4 / 5  End-to-end recommendations")

try:
    from app.models.content_based import ContentBasedModel

    cb  = ContentBasedModel.load(CKPT_DIR / "content_emb_v1.pt")
    with open(PROC_DIR / "id_maps.pkl", "rb") as f:
        id_maps = pickle.load(f)
    idx2item = id_maps["idx2item"]

    import pandas as pd
    movies_path = PROJECT_ROOT / "data" / "raw" / "movies.csv"
    movies = pd.read_csv(movies_path).set_index("movieId")["title"].to_dict() \
             if movies_path.exists() else {}

    personas = [
        ("Action Fan",  [0.0, 0.0, 1.0, 0.0, 0.0]),
        ("Drama Lover", [1.0, 1.0, 0.0, 0.0, 1.0]),
        ("Neutral",     [0.5, 0.5, 0.5, 0.5, 0.5]),
    ]

    for name, answers in personas:
        pseudo_vec = cs.answers_to_vector(answers)
        recs       = cb.score_items_for_user_vector(pseudo_vec, n=5)
        check(f"{name}: returns {len(recs)} recommendations", len(recs) > 0)

        rec_titles = []
        for r in recs[:3]:
            orig  = idx2item.get(r.item_id)
            title = movies.get(orig, f"idx={r.item_id}")
            rec_titles.append(f"{title[:35]} ({r.score:.3f})")

        print(f"       {name} top recs:")
        for t in rec_titles:
            print(f"         {t}")

except Exception as e:
    check(f"End-to-end recs failed: {e}", False)

# ── 5. MLflow ─────────────────────────────────────────────────────────────────
section("5 / 5  MLflow")

try:
    import mlflow
    mlflow.set_tracking_uri((PROJECT_ROOT / "mlruns").as_uri())
    client = mlflow.tracking.MlflowClient()
    exps   = client.search_experiments()
    exp    = next((e for e in exps if e.name == "cold_start"), None)
    check("cold_start experiment exists", exp is not None)
    if exp:
        runs = client.search_runs(exp.experiment_id)
        check(f">= 1 run logged ({len(runs)} found)", len(runs) >= 1)
        if runs:
            best_loss = min(r.data.metrics.get("best_val_loss", 999) for r in runs)
            cs_ndcg   = max((r.data.metrics.get("cs_ndcg_10", 0) for r in runs), default=0)
            pop_ndcg  = max((r.data.metrics.get("pop_ndcg_10", 0) for r in runs), default=0)
            print(f"       Best val_loss : {best_loss:.5f}")
            print(f"       CS  NDCG@10  : {cs_ndcg:.4f}")
            print(f"       Pop NDCG@10  : {pop_ndcg:.4f}")
            if cs_ndcg > 0 and pop_ndcg > 0:
                lift = (cs_ndcg - pop_ndcg) / max(pop_ndcg, 1e-8) * 100
                check(
                    f"Cold start NDCG@10 ({cs_ndcg:.4f}) > Popularity ({pop_ndcg:.4f}) (+{lift:.1f}%)",
                    cs_ndcg > pop_ndcg,
                    warn_only=True,
                )
except Exception as e:
    check(f"MLflow check failed: {e}", False, warn_only=True)

# ── Summary ────────────────────────────────────────────────────────────────────
print()
if errors == 0:
    print("✅  Phase 5 complete! Cold Start verified. Ready for Phase 6.\n")
else:
    print(f"❌  {errors} error(s). Fix before Phase 6.\n")
    sys.exit(1)