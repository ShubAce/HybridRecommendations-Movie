"""
scripts/verify_setup.py
------------------------
Run after Phase 0 setup to confirm everything is in place.

Usage:
    python scripts/verify_setup.py

Checks:
  ✅ Python version >= 3.10
  ✅ All required packages importable
  ✅ data/raw/ files present (if already downloaded)
  ✅ .env file exists
  ✅ app package importable
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PASS = "✅"
FAIL = "❌"
WARN = "⚠️ "

errors = 0


def check(label: str, condition: bool, warn_only: bool = False) -> None:
    global errors
    if condition:
        print(f"  {PASS}  {label}")
    else:
        tag = WARN if warn_only else FAIL
        print(f"  {tag}  {label}")
        if not warn_only:
            errors += 1


print("\n=== HybridRec Phase 0 — Setup Verification ===\n")

# ── Python version ────────────────────────────────────────────────────────────
print("[1] Python version")
major, minor = sys.version_info[:2]
check(f"Python {major}.{minor} (need >= 3.10)", (major, minor) >= (3, 10))

# ── Package imports ───────────────────────────────────────────────────────────
print("\n[2] Required packages")
packages = {
    "torch": "torch",
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "surprise": "scikit-surprise",
    "implicit": "implicit",
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "pydantic": "pydantic",
    "pydantic_settings": "pydantic-settings",
    "mlflow": "mlflow",
    "pyarrow": "pyarrow",
    "tqdm": "tqdm",
    "dotenv": "python-dotenv",
}

for import_name, pip_name in packages.items():
    try:
        __import__(import_name)
        check(f"{pip_name}", True)
    except ImportError:
        check(f"{pip_name}  →  pip install {pip_name}", False)

# ── Data files ────────────────────────────────────────────────────────────────
print("\n[3] Raw data files")
raw_dir = PROJECT_ROOT / "data" / "raw"
required_files = [
    "ratings.csv",
    "movies.csv",
    "tags.csv",
    "genome-scores.csv",
    "genome-tags.csv",
    "links.csv",
]
for fname in required_files:
    fpath = raw_dir / fname
    if fpath.exists():
        size_mb = fpath.stat().st_size / 1e6
        check(f"{fname:<25} ({size_mb:.0f} MB)", True)
    else:
        check(f"{fname} — run: python scripts/download_data.py", False, warn_only=True)

# ── Environment ───────────────────────────────────────────────────────────────
print("\n[4] Environment")
env_path = PROJECT_ROOT / ".env"
check(".env file exists", env_path.exists(), warn_only=True)
if not env_path.exists():
    print(f"       → cp .env.example .env")

# ── App package ───────────────────────────────────────────────────────────────
print("\n[5] App package")
try:
    from app.core.config import settings
    check("app.core.config imports OK", True)
    check(f"CORS origins: {settings.cors_origins}", True)
except Exception as e:
    check(f"app.core.config import failed: {e}", False)

try:
    from app.models.base import BaseRecommender, ItemScore
    check("app.models.base imports OK", True)
except Exception as e:
    check(f"app.models.base import failed: {e}", False)

# ── Quick pandas load test ─────────────────────────────────────────────────────
ratings_path = PROJECT_ROOT / "data" / "raw" / "ratings.csv"
if ratings_path.exists():
    print("\n[6] ratings.csv load test")
    try:
        import pandas as pd
        df = pd.read_csv(ratings_path, nrows=1000)
        expected_cols = {"userId", "movieId", "rating", "timestamp"}
        check(f"Columns correct: {list(df.columns)}", expected_cols <= set(df.columns))
        check(f"Sample load (1000 rows) OK", len(df) == 1000)
    except Exception as e:
        check(f"pandas load failed: {e}", False)

# ── Summary ───────────────────────────────────────────────────────────────────
print()
if errors == 0:
    print("✅  All checks passed. Phase 0 setup complete!\n")
else:
    print(f"❌  {errors} error(s) found. Fix them before proceeding to Phase 1.\n")
    sys.exit(1)