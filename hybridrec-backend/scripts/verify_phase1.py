"""
scripts/verify_phase1.py
------------------------
Run after Phase 1 to confirm all artifacts were produced correctly.

Usage (from hybridrec-backend/):
    python scripts/verify_phase1.py

Checks:
  - All 5 processed artifacts exist and have correct shapes / columns
  - id_maps are internally consistent (round-trip check)
  - Item features have exactly 1149 columns
  - Train has label column; val/test do not require negatives
  - No NaN values in item features
  - Metrics module runs correctly (quick unit smoke test)
"""

import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

PASS = "  ✅"
FAIL = "  ❌"
WARN = "  ⚠️ "

errors = 0
warnings = 0

PROC_DIR = PROJECT_ROOT / "data" / "processed"
EXPECTED_FEATURE_DIM = 1149


def check(label: str, condition: bool, warn_only: bool = False):
    global errors, warnings
    if condition:
        print(f"{PASS}  {label}")
    else:
        tag = WARN if warn_only else FAIL
        print(f"{tag}  {label}")
        if warn_only:
            warnings += 1
        else:
            errors += 1


def section(title: str):
    print(f"\n[{'—'*2}] {title}")


print("\n=== HybridRec Phase 1 — Artifact Verification ===")

# ── 1. Files exist ─────────────────────────────────────────────────────────────
section("1 / 5  Artifact files")

required = {
    "train.parquet":         PROC_DIR / "train.parquet",
    "val.parquet":           PROC_DIR / "val.parquet",
    "test.parquet":          PROC_DIR / "test.parquet",
    "item_features.parquet": PROC_DIR / "item_features.parquet",
    "id_maps.pkl":           PROC_DIR / "id_maps.pkl",
}

for name, path in required.items():
    if path.exists():
        size_mb = path.stat().st_size / 1e6
        check(f"{name:<30} ({size_mb:.1f} MB)", True)
    else:
        check(f"{name:<30} MISSING — run scripts/preprocess.py", False)

if errors > 0:
    print(f"\n{FAIL}  Artifacts missing. Run scripts/preprocess.py first.\n")
    sys.exit(1)

# ── 2. id_maps ─────────────────────────────────────────────────────────────────
section("2 / 5  id_maps.pkl")

with open(PROC_DIR / "id_maps.pkl", "rb") as f:
    id_maps = pickle.load(f)

check("Keys present: user2idx, idx2user, item2idx, idx2item",
      all(k in id_maps for k in ["user2idx", "idx2user", "item2idx", "idx2item"]))

u2i, i2u = id_maps["user2idx"], id_maps["idx2user"]
m2i, i2m = id_maps["item2idx"], id_maps["idx2item"]

check(f"user2idx size = idx2user size ({len(u2i)})", len(u2i) == len(i2u))
check(f"item2idx size = idx2item size ({len(m2i)})", len(m2i) == len(i2m))

# Round-trip check
sample_users = list(u2i.items())[:5]
rt_ok = all(i2u[new_idx] == orig for orig, new_idx in sample_users)
check("User ID round-trip OK (orig → new → orig)", rt_ok)

sample_items = list(m2i.items())[:5]
rt_ok = all(i2m[new_idx] == orig for orig, new_idx in sample_items)
check("Item ID round-trip OK (orig → new → orig)", rt_ok)

# Contiguous check
user_indices = sorted(u2i.values())
item_indices = sorted(m2i.values())
check(f"User indices contiguous 0..{len(u2i)-1}", user_indices == list(range(len(u2i))))
check(f"Item indices contiguous 0..{len(m2i)-1}", item_indices == list(range(len(m2i))))

print(f"       n_users = {len(u2i):,}   n_items = {len(m2i):,}")

# ── 3. Item features ───────────────────────────────────────────────────────────
section("3 / 5  item_features.parquet")

item_features = pd.read_parquet(PROC_DIR / "item_features.parquet")
n_items_feat, n_feat_cols = item_features.shape

check(f"Shape: ({n_items_feat:,} × {n_feat_cols})", True)
check(f"Feature dim = {EXPECTED_FEATURE_DIM}", n_feat_cols == EXPECTED_FEATURE_DIM)
check(f"n_items matches id_maps ({len(m2i):,})", n_items_feat == len(m2i))
check("No NaN values in features", not item_features.isna().any().any())
check("No infinite values", not np.isinf(item_features.values).any())

# Check column groups
tag_cols   = [c for c in item_features.columns if c.startswith("tag_")]
genre_cols = [c for c in item_features.columns if c.startswith("genre_")]
year_cols  = [c for c in item_features.columns if c == "year_norm"]
check(f"Genome tag columns: {len(tag_cols)} (expect 1128)",   len(tag_cols) == 1128)
check(f"Genre columns:      {len(genre_cols)} (expect 20)",    len(genre_cols) == 20)
check(f"Year column:        {len(year_cols)} (expect 1)",       len(year_cols) == 1)

# ── 4. Interaction splits ──────────────────────────────────────────────────────
section("4 / 5  Interaction splits")

train = pd.read_parquet(PROC_DIR / "train.parquet")
val   = pd.read_parquet(PROC_DIR / "val.parquet")
test  = pd.read_parquet(PROC_DIR / "test.parquet")

check(f"train shape: {train.shape}", True)
check(f"val   shape: {val.shape}",   True)
check(f"test  shape: {test.shape}",  True)
check("train has 'label' column",  "label" in train.columns)
check("val   has 'label' column",  "label" in val.columns)
check("test  has 'label' column",  "label" in test.columns)

# Label distribution in train
if "label" in train.columns:
    n_pos = (train["label"] == 1).sum()
    n_neg = (train["label"] == 0).sum()
    ratio = n_neg / n_pos if n_pos > 0 else 0
    check(f"Train pos/neg ratio ~4:1 (got {ratio:.1f}:1)", 3.5 <= ratio <= 4.5)

# All user/item IDs in val/test are in train
train_users = set(train["userId"].unique())
train_items = set(train["movieId"].unique())
if len(val) > 0:
    check("Val users all in train",  set(val["userId"].unique()).issubset(train_users))
    check("Val items all in train",  set(val["movieId"].unique()).issubset(train_items))
if len(test) > 0:
    check("Test users all in train", set(test["userId"].unique()).issubset(train_users))
    check("Test items all in train", set(test["movieId"].unique()).issubset(train_items))

# No ID leakage beyond n_users / n_items
n_users = len(u2i)
n_items = len(m2i)
check(f"Train userIds in [0, {n_users-1}]",  train["userId"].between(0, n_users-1).all())
check(f"Train itemIds in [0, {n_items-1}]",  train["movieId"].between(0, n_items-1).all())

# ── 5. Metrics module smoke test ───────────────────────────────────────────────
section("5 / 5  Metrics module smoke test")

try:
    from app.utils.metrics import ndcg_at_k, precision_at_k, recall_at_k, evaluate_all_k

    recs = {0: [1, 2, 3, 4, 5], 1: [6, 7, 8, 9, 10]}
    gt   = {0: {1, 2, 3},       1: {6, 7}}
    results = evaluate_all_k(recs, gt, ks=[5, 10])

    check("evaluate_all_k runs without error", True)
    check("ndcg@5 in results",     "ndcg@5"      in results)
    check("precision@5 in results","precision@5" in results)
    check("recall@5 in results",   "recall@5"    in results)
    check(f"ndcg@5 = 1.0 for perfect recs ({results.get('ndcg@5', 0):.3f})",
          abs(results.get("ndcg@5", 0) - 1.0) < 1e-6)
except ImportError as e:
    check(f"app.utils.metrics import failed: {e}", False)

# ── Summary ────────────────────────────────────────────────────────────────────
print()
if errors == 0 and warnings == 0:
    print("✅  Phase 1 complete! All artifacts verified. Ready for Phase 2.\n")
elif errors == 0:
    print(f"✅  Phase 1 complete with {warnings} warning(s). Ready for Phase 2.\n")
else:
    print(f"❌  {errors} error(s) found. Fix before proceeding to Phase 2.\n")
    sys.exit(1)