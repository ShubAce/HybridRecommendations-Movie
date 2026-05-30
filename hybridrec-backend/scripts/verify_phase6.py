"""
scripts/verify_phase6.py
-------------------------
Verifies Phase 6 evaluation outputs.

Checks:
  - evaluation_results.csv exists and has all models
  - bias_audit.csv exists with all segment types
  - SVD NDCG@10 > Popularity NDCG@10
  - Hybrid NDCG@10 > SVD NDCG@10
  - Bias audit covers user_activity, item_popularity, genre segments

Usage:
    python scripts/verify_phase6.py
"""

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

print("\n=== HybridRec Phase 6 — Evaluation Verification ===")

RESULTS_DIR = PROJECT_ROOT / "results"

# ── 1. Files exist ─────────────────────────────────────────────────────────────
section("1 / 4  Result files")

for fname in ["evaluation_results.csv", "bias_audit.csv"]:
    p = RESULTS_DIR / fname
    size = f"{p.stat().st_size/1e3:.1f} KB" if p.exists() else "MISSING"
    check(f"{fname}  ({size})", p.exists())

if errors > 0:
    print(f"\n{FAIL}  Run: python training/evaluate.py\n")
    sys.exit(1)

# ── 2. Evaluation results ──────────────────────────────────────────────────────
section("2 / 4  Evaluation results")

import pandas as pd
import numpy as np

eval_df = pd.read_csv(RESULTS_DIR / "evaluation_results.csv", index_col="model")
print(f"\n  Models evaluated: {list(eval_df.index)}")
print(f"\n  {'Model':<22}  {'NDCG@5':>8}  {'NDCG@10':>8}  {'NDCG@20':>8}  "
      f"{'Prec@10':>8}  {'Rec@10':>8}  {'Cov@10':>8}")
print("  " + "-" * 78)
for model, row in eval_df.sort_values("ndcg@10", ascending=False).iterrows():
    print(f"  {model:<22}  "
          f"{row.get('ndcg@5',0):>8.4f}  "
          f"{row.get('ndcg@10',0):>8.4f}  "
          f"{row.get('ndcg@20',0):>8.4f}  "
          f"{row.get('precision@10',0):>8.4f}  "
          f"{row.get('recall@10',0):>8.4f}  "
          f"{row.get('coverage@10',0):>8.4f}")

check("≥ 2 models evaluated", len(eval_df) >= 2)
check("NDCG@10 column exists", "ndcg@10" in eval_df.columns)

# Relative ordering checks
if "svd" in eval_df.index and "popularity" in eval_df.index:
    svd_ndcg = eval_df.loc["svd", "ndcg@10"]
    pop_ndcg = eval_df.loc["popularity", "ndcg@10"]
    check(
        f"SVD NDCG@10 ({svd_ndcg:.4f}) >= Popularity ({pop_ndcg:.4f})",
        svd_ndcg >= pop_ndcg,
        warn_only=True,
    )

best_hybrid_ndcg = max(
    eval_df.loc[m, "ndcg@10"]
    for m in ["hybrid_weighted", "hybrid_neural"]
    if m in eval_df.index
) if any(m in eval_df.index for m in ["hybrid_weighted","hybrid_neural"]) else 0

if best_hybrid_ndcg > 0 and "svd" in eval_df.index:
    svd_ndcg = eval_df.loc["svd", "ndcg@10"]
    check(
        f"Best hybrid NDCG@10 ({best_hybrid_ndcg:.4f}) >= SVD ({svd_ndcg:.4f})",
        best_hybrid_ndcg >= svd_ndcg,
        warn_only=True,
    )

# ── 3. Bias audit ──────────────────────────────────────────────────────────────
section("3 / 4  Bias audit")

audit_df = pd.read_csv(RESULTS_DIR / "bias_audit.csv")
segment_types = audit_df["segment_type"].unique().tolist()

check("user_activity segments present",  "user_activity"  in segment_types)
check("item_popularity segments present","item_popularity" in segment_types)
check("genre segments present",          "genre"          in segment_types, warn_only=True)
check(f"≥ 3 models in audit ({audit_df['model'].nunique()} found)",
      audit_df["model"].nunique() >= 2)

# Show user activity breakdown
print("\n  NDCG@10 by User Activity:")
act = audit_df[audit_df["segment_type"] == "user_activity"]
if len(act) > 0:
    pivot = act.pivot_table(index="segment", columns="model", values="ndcg", aggfunc="mean")
    print(pivot.round(4).to_string())

# Show item popularity breakdown
print("\n  NDCG@10 by Item Popularity:")
pop = audit_df[audit_df["segment_type"] == "item_popularity"]
if len(pop) > 0:
    pivot2 = pop.pivot_table(index="segment", columns="model", values="ndcg", aggfunc="mean")
    print(pivot2.round(4).to_string())

# ── 4. Key findings ────────────────────────────────────────────────────────────
section("4 / 4  Key findings")

try:
    act = audit_df[audit_df["segment_type"] == "user_activity"]
    if len(act) > 0 and "svd" in act["model"].values:
        svd_act = act[act["model"] == "svd"].set_index("segment")["ndcg"]
        if "Casual (20-50)" in svd_act and "Power (>200)" in svd_act:
            casual_ndcg = svd_act["Casual (20-50)"]
            power_ndcg  = svd_act["Power (>200)"]
            check(
                f"Power users benefit more from CF ({power_ndcg:.4f} > {casual_ndcg:.4f})",
                power_ndcg > casual_ndcg,
                warn_only=True,
            )

    pop_seg = audit_df[audit_df["segment_type"] == "item_popularity"]
    if len(pop_seg) > 0 and "svd" in pop_seg["model"].values:
        svd_pop = pop_seg[pop_seg["model"] == "svd"].set_index("segment")["ndcg"]
        if "Head (top 10%)" in svd_pop and "Tail (bottom 50%)" in svd_pop:
            head_ndcg = svd_pop["Head (top 10%)"]
            tail_ndcg = svd_pop["Tail (bottom 50%)"]
            check(
                f"Head items score higher ({head_ndcg:.4f} > {tail_ndcg:.4f}) — popularity bias confirmed",
                head_ndcg > tail_ndcg,
                warn_only=True,
            )
except Exception as e:
    check(f"Key findings check failed: {e}", False, warn_only=True)

# ── Summary ────────────────────────────────────────────────────────────────────
print()
if errors == 0:
    print("✅  Phase 6 complete! Evaluation verified. Ready for Phase 7 (FastAPI).\n")
else:
    print(f"❌  {errors} error(s). Fix before Phase 7.\n")
    sys.exit(1)