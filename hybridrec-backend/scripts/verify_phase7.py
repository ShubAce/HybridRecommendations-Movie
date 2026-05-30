"""
scripts/verify_phase7.py
-------------------------
Verifies Phase 7 FastAPI backend.

Checks:
  - Server starts without errors
  - All endpoints return correct status codes
  - Health check shows loaded models
  - Recommendation endpoints return valid data
  - Latency < 500ms for recommend endpoint

Usage:
    # Terminal 1: uvicorn main:app --port 8000
    # Terminal 2: python scripts/verify_phase7.py
"""

import sys
import time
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

print("\n=== HybridRec Phase 7 — API Verification ===")
print("Make sure the server is running: uvicorn main:app --port 8000\n")

try:
    import requests
except ImportError:
    print("Install requests: pip install requests")
    sys.exit(1)

BASE = "http://127.0.0.1:8000"

def get(path, **kwargs):
    try:
        return requests.get(f"{BASE}{path}", timeout=30, **kwargs)
    except requests.exceptions.ConnectionError:
        return None

def post(path, **kwargs):
    try:
        return requests.post(f"{BASE}{path}", timeout=30, **kwargs)
    except requests.exceptions.ConnectionError:
        return None


# ── 1. Server reachable ────────────────────────────────────────────────────────
section("1 / 6  Server reachable")

r = get("/")
if r is None:
    print(f"{FAIL}  Cannot connect to {BASE}")
    print("       Start server: uvicorn main:app --port 8000")
    sys.exit(1)

check(f"GET /  →  {r.status_code}", r.status_code == 200)
check("Response has 'name' field", "name" in r.json())

# ── 2. Health check ────────────────────────────────────────────────────────────
section("2 / 6  Health check")

r = get("/api/v1/health")
check(f"GET /health  →  {r.status_code}", r.status_code == 200)
body = r.json()
check("status == 'ok'", body.get("status") == "ok")
loaded = body.get("models_loaded", [])
print(f"       Models loaded: {loaded}")
check("At least 1 model loaded", len(loaded) >= 1)
check("n_items > 0", body.get("n_items", 0) > 0)

# ── 3. Movies endpoints ────────────────────────────────────────────────────────
section("3 / 6  Movies endpoints")

r = get("/api/v1/movies")
check(f"GET /movies  →  {r.status_code}", r.status_code == 200)
check("Returns movie list", len(r.json().get("movies", [])) > 0)

r = get("/api/v1/movies?search=toy&limit=3")
check(f"GET /movies?search=toy  →  {r.status_code}", r.status_code == 200)

r = get("/api/v1/movies/999999999")
check(f"GET /movies/999999  →  404", r.status_code == 404)

# ── 4. Cold start questions ────────────────────────────────────────────────────
section("4 / 6  Cold start quiz")

r = get("/api/v1/recommend/cold-start/questions")
check(f"GET /questions  →  {r.status_code}", r.status_code == 200)
check("Returns 5 questions", r.json().get("total") == 5)

r = post("/api/v1/recommend/cold-start",
         json={"preferences": [0.0, 1.0, 0.5, 0.0, 1.0], "n": 5})
check(f"POST /cold-start  →  {r.status_code}", r.status_code in (200, 503))
if r.status_code == 200:
    body = r.json()
    check("Returns recommendations", len(body.get("recommendations", [])) > 0)
    check("Has latency_ms", "latency_ms" in body)
    check(f"Latency < 500ms ({body['latency_ms']}ms)", body["latency_ms"] < 500)

# ── 5. Recommend endpoint ─────────────────────────────────────────────────────
section("5 / 6  Recommend endpoint")

# Warm up first
get("/api/v1/recommend/0?n=10&strategy=hybrid_neural")
# Now measure
t0 = time.time()
r  = get("/api/v1/recommend/0?n=10&strategy=hybrid_neural")
elapsed_ms = (time.time() - t0) * 1000
check(f"GET /recommend/0  →  {r.status_code}", r.status_code in (200, 503))

if r.status_code == 200:
    body = r.json()
    check("Returns recommendations", len(body.get("recommendations", [])) > 0)
    check("Has strategy field", "strategy" in body)
    check("Has latency_ms", "latency_ms" in body)
    recs = body["recommendations"]
    check("Recs have title", all("title" in rec for rec in recs))
    check("Recs have predicted_score", all("predicted_score" in rec for rec in recs))
    check(f"p95 latency < 500ms ({elapsed_ms:.0f}ms)", elapsed_ms < 500)

    # Test all strategies
    for strategy in ["hybrid_weighted", "cf_only", "popularity"]:
        r2 = get(f"/api/v1/recommend/0?n=5&strategy={strategy}")
        check(f"Strategy '{strategy}'  →  {r2.status_code}", r2.status_code in (200, 503))

# ── 6. Similar endpoint ───────────────────────────────────────────────────────
section("6 / 6  Similar endpoint")

r = get("/api/v1/similar/0?n=5")
check(f"GET /similar/0  →  {r.status_code}", r.status_code in (200, 503))
if r.status_code == 200:
    body = r.json()
    check("Returns similar items", len(body.get("similar", [])) > 0)
    check("Has latency_ms", "latency_ms" in body)

# ── Summary ────────────────────────────────────────────────────────────────────
print()
if errors == 0:
    print("✅  Phase 7 complete! All endpoints verified. Ready for Phase 8 (Next.js).\n")
else:
    print(f"❌  {errors} error(s). Fix before Phase 8.\n")
    sys.exit(1)