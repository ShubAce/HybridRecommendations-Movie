# HybridRec — Phases & Project Structure

> **Stack:** Python (FastAPI) backend · Next.js frontend · MovieLens 25M

---

## Backend Folder Structure

```
hybridrec-backend/
│
├── app/                            # Core application package
│   │
│   ├── api/                        # All route handlers (FastAPI routers)
│   │   ├── __init__.py
│   │   ├── deps.py                 # Shared dependencies (get_db, get_model, auth)
│   │   ├── v1/
│   │   │   ├── __init__.py
│   │   │   ├── router.py           # Aggregates all v1 routes
│   │   │   ├── recommend.py        # GET /recommend/{user_id}
│   │   │   ├── cold_start.py       # POST /recommend/cold-start
│   │   │   ├── similar.py          # GET /similar/{movie_id}
│   │   │   ├── movies.py           # GET /movies, GET /movies/{movie_id}
│   │   │   ├── users.py            # GET /users/{user_id}/history
│   │   │   └── health.py           # GET /health, GET /metrics
│   │
│   ├── core/                       # App-wide config and startup
│   │   ├── __init__.py
│   │   ├── config.py               # Settings via pydantic-settings (.env parsing)
│   │   ├── logging.py              # Structured logging setup
│   │   └── startup.py              # Load models into memory at app startup
│   │
│   ├── models/                     # ML model definitions (PyTorch / sklearn)
│   │   ├── __init__.py
│   │   ├── collaborative.py        # SVD / ALS matrix factorization
│   │   ├── content_based.py        # Item embedding MLP (genome + genre + year)
│   │   ├── hybrid.py               # Fusion layer (weighted blend + neural)
│   │   ├── cold_start.py           # Preference elicitation MLP
│   │   └── base.py                 # Abstract BaseRecommender interface
│   │
│   ├── schemas/                    # Pydantic request / response schemas
│   │   ├── __init__.py
│   │   ├── recommend.py            # RecommendRequest, RecommendResponse
│   │   ├── cold_start.py           # ColdStartRequest, ColdStartResponse
│   │   ├── movie.py                # Movie, MovieDetail schemas
│   │   └── metrics.py              # ModelMetrics schema
│   │
│   ├── services/                   # Business logic layer (between routes & models)
│   │   ├── __init__.py
│   │   ├── recommender_service.py  # Orchestrates CF + CB + Hybrid scoring
│   │   ├── cold_start_service.py   # Runs preference quiz → pseudo-vector → recs
│   │   ├── similarity_service.py   # Item-to-item similarity lookup
│   │   └── cache_service.py        # In-memory recommendation cache (dict / Redis)
│   │
│   ├── data/                       # Data access layer
│   │   ├── __init__.py
│   │   ├── loader.py               # Loads parquet/CSV files into memory at startup
│   │   ├── movie_store.py          # Movie metadata lookup by ID
│   │   └── user_store.py           # User interaction history lookup
│   │
│   └── utils/                      # Stateless helper functions
│       ├── __init__.py
│       ├── metrics.py              # NDCG@K, Precision@K, Recall@K, Coverage
│       ├── preprocessing.py        # Temporal split, ID remapping, normalization
│       ├── negative_sampling.py    # BPR negative sampling utilities
│       └── formatting.py           # Response formatting helpers
│
├── training/                       # Standalone training scripts (not imported by API)
│   ├── train_cf.py                 # Train SVD / ALS, save checkpoint
│   ├── train_content.py            # Train item embedding MLP
│   ├── train_hybrid.py             # Train fusion layer
│   ├── train_cold_start.py         # Train preference elicitation MLP
│   └── evaluate.py                 # Full evaluation suite + bias audit
│
├── notebooks/                      # Jupyter notebooks (EDA, prototyping)
│   ├── 01_eda.ipynb                # Dataset exploration, distributions, sparsity
│   ├── 02_baseline_cf.ipynb        # SVD / ALS prototyping
│   ├── 03_content_based.ipynb      # Genome embedding exploration
│   ├── 04_hybrid_fusion.ipynb      # Fusion strategy comparison
│   └── 05_cold_start.ipynb         # Cold start module design & testing
│
├── scripts/                        # One-off utility scripts
│   ├── download_data.py            # Downloads MovieLens 25M, verifies checksums
│   ├── preprocess.py               # Runs full preprocessing pipeline → processed/
│   ├── build_cache.py              # Pre-computes top-100 recs for all users
│   └── export_embeddings.py        # Exports item embeddings to .npy for inspection
│
├── data/
│   ├── raw/                        # Downloaded MovieLens 25M files (gitignored)
│   │   ├── ratings.csv
│   │   ├── movies.csv
│   │   ├── tags.csv
│   │   ├── genome-scores.csv
│   │   └── genome-tags.csv
│   └── processed/                  # Output of scripts/preprocess.py (gitignored)
│       ├── train.parquet
│       ├── val.parquet
│       ├── test.parquet
│       ├── item_features.parquet
│       └── id_maps.pkl
│
├── checkpoints/                    # Saved model weights (gitignored)
│   ├── cf_svd_128.pkl
│   ├── content_emb_v1.pt
│   ├── hybrid_neural_v1.pt
│   └── cold_start_mlp_v1.pt
│
├── mlruns/                         # MLflow experiment tracking (gitignored)
│
├── tests/
│   ├── unit/
│   │   ├── test_metrics.py
│   │   ├── test_preprocessing.py
│   │   └── test_schemas.py
│   ├── integration/
│   │   ├── test_recommend_endpoint.py
│   │   └── test_cold_start_endpoint.py
│   └── conftest.py                 # Pytest fixtures
│
├── .env                            # Local environment variables (gitignored)
├── .env.example                    # Template for environment variables
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt            # pytest, black, ruff, mypy
├── pyproject.toml                  # Black + ruff config
└── main.py                         # Uvicorn entrypoint → creates FastAPI app
```

---

## Frontend Folder Structure (Next.js)

```
hybridrec-frontend/
│
├── app/                            # Next.js 14 App Router
│   ├── layout.tsx                  # Root layout (fonts, global providers)
│   ├── page.tsx                    # Landing / home page
│   ├── globals.css
│   │
│   ├── recommend/
│   │   └── [userId]/
│   │       └── page.tsx            # /recommend/42 — returning user recs page
│   │
│   ├── cold-start/
│   │   └── page.tsx                # /cold-start — preference quiz + results
│   │
│   ├── movies/
│   │   ├── page.tsx                # /movies — searchable movie explorer
│   │   └── [movieId]/
│   │       └── page.tsx            # /movies/318 — movie detail + similar items
│   │
│   └── compare/
│       └── page.tsx                # /compare — model metrics comparison charts
│
├── components/
│   ├── ui/                         # Shadcn / base design system components
│   │   ├── button.tsx
│   │   ├── card.tsx
│   │   ├── badge.tsx
│   │   └── skeleton.tsx
│   │
│   ├── recommend/
│   │   ├── RecommendationCard.tsx  # Single movie recommendation tile
│   │   ├── RecommendationGrid.tsx  # Grid of RecommendationCards
│   │   └── UserSearchBar.tsx       # User ID input with autocomplete
│   │
│   ├── cold-start/
│   │   ├── PreferenceQuiz.tsx      # Stepper: 5 pairwise movie questions
│   │   ├── MoviePairCard.tsx       # A vs B choice card
│   │   └── ResultsPanel.tsx        # Shows recs after quiz completion
│   │
│   ├── movies/
│   │   ├── MovieCard.tsx           # Movie thumbnail + genre badges
│   │   ├── MovieSearch.tsx         # Search input with debounce
│   │   └── SimilarMovies.tsx       # Horizontal scroll of similar items
│   │
│   └── shared/
│       ├── Navbar.tsx
│       ├── LoadingSpinner.tsx
│       ├── ErrorBoundary.tsx
│       └── MetricsBadge.tsx        # NDCG / Precision badge chip
│
├── lib/
│   ├── api.ts                      # Typed API client (fetch wrappers for backend)
│   ├── types.ts                    # Shared TypeScript interfaces
│   └── utils.ts                    # cn(), formatScore(), truncate() helpers
│
├── hooks/
│   ├── useRecommendations.ts       # SWR hook → GET /recommend/{userId}
│   ├── useSimilarMovies.ts         # SWR hook → GET /similar/{movieId}
│   └── useColdStart.ts             # State machine for quiz flow
│
├── public/
│   └── placeholder-poster.png
│
├── .env.local                      # NEXT_PUBLIC_API_URL=http://localhost:8000
├── next.config.ts
├── tailwind.config.ts
├── tsconfig.json
└── package.json
```

---

## Key File Responsibilities

### Backend

| File                                  | Responsibility                                                    |
| ------------------------------------- | ----------------------------------------------------------------- |
| `app/core/config.py`                  | Reads `.env` — model checkpoint paths, cache size, CORS origins   |
| `app/core/startup.py`                 | On app boot: loads all model checkpoints + precomputes rec cache  |
| `app/services/recommender_service.py` | Core logic: given user_id → CF score + CB score → fusion → top-N  |
| `app/services/cold_start_service.py`  | Preference answers → MLP → pseudo-vector → recommender_service    |
| `app/api/v1/deps.py`                  | FastAPI `Depends()` for injecting model/cache into route handlers |
| `app/data/loader.py`                  | Loads `item_features.parquet` and `id_maps.pkl` once at startup   |
| `training/evaluate.py`                | Full offline eval + bias audit — run separately, not part of API  |

### Frontend

| File                                       | Responsibility                                                          |
| ------------------------------------------ | ----------------------------------------------------------------------- |
| `lib/api.ts`                               | All `fetch()` calls to backend — typed with TypeScript interfaces       |
| `hooks/useColdStart.ts`                    | Manages 5-step quiz state (current question, answers, loading, results) |
| `components/cold-start/PreferenceQuiz.tsx` | Animated stepper — the main differentiator of the UI                    |
| `app/compare/page.tsx`                     | Recharts bar chart — side-by-side NDCG@10 across all models             |

---

## Environment Variables

### Backend `.env.example`

```bash
# Model checkpoints
CF_CHECKPOINT_PATH=checkpoints/cf_svd_128.pkl
CONTENT_CHECKPOINT_PATH=checkpoints/content_emb_v1.pt
HYBRID_CHECKPOINT_PATH=checkpoints/hybrid_neural_v1.pt
COLD_START_CHECKPOINT_PATH=checkpoints/cold_start_mlp_v1.pt

# Data
ITEM_FEATURES_PATH=data/processed/item_features.parquet
ID_MAPS_PATH=data/processed/id_maps.pkl

# Server
CORS_ORIGINS=http://localhost:3000
CACHE_MAX_USERS=200000
TOP_N_DEFAULT=10
LOG_LEVEL=INFO
```

### Frontend `.env.local`

```bash
NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1
```

---

---

# PHASES.md

## Phase Overview

| Phase | Name                    | Duration   | Status         |
| ----- | ----------------------- | ---------- | -------------- |
| 0     | Setup & Data            | Days 1–2   | ⬜ Not started |
| 1     | EDA & Preprocessing     | Days 3–5   | ⬜ Not started |
| 2     | Baseline CF Model       | Days 6–8   | ⬜ Not started |
| 3     | Content-Based Model     | Days 9–11  | ⬜ Not started |
| 4     | Hybrid Fusion           | Days 12–14 | ⬜ Not started |
| 5     | Cold Start Module       | Days 15–18 | ⬜ Not started |
| 6     | Evaluation & Bias Audit | Days 19–21 | ⬜ Not started |
| 7     | FastAPI Backend         | Days 22–25 | ⬜ Not started |
| 8     | Next.js Frontend        | Days 26–29 | ⬜ Not started |
| 9     | Polish & GitHub         | Day 30     | ⬜ Not started |

---

## Phase 0 — Setup & Data (Days 1–2)

**Goal:** Reproducible environment + raw data downloaded and verified.

### Tasks

- [ ] Create GitHub repo with `hybridrec-backend/` and `hybridrec-frontend/` folders
- [ ] Set up Python virtual environment, install `requirements.txt`
- [ ] Write `scripts/download_data.py` — downloads MovieLens 25M, verifies MD5 checksums
- [ ] Add `.gitignore` — ignore `data/raw/`, `data/processed/`, `checkpoints/`, `mlruns/`
- [ ] Scaffold backend folder structure (all `__init__.py` files, empty modules)
- [ ] Scaffold Next.js app with `npx create-next-app` + Tailwind + shadcn/ui
- [ ] Confirm `ratings.csv` loads into pandas without error

### Checkpoint ✅

```
data/raw/ratings.csv      # 25M rows
data/raw/movies.csv       # 62,423 rows
data/raw/genome-scores.csv
```

---

## Phase 1 — EDA & Preprocessing (Days 3–5)

**Goal:** Understand the dataset deeply. Produce clean, split data artifacts for all downstream models.

### EDA Tasks (`notebooks/01_eda.ipynb`)

- [ ] Rating distribution (histogram of 0.5–5.0 ratings)
- [ ] User activity distribution — how many users have <20, 20–50, 50–200, >200 ratings?
- [ ] Item popularity distribution — long tail visualization
- [ ] Sparsity calculation: `1 - (nnz / (n_users * n_items))`
- [ ] Temporal distribution of ratings by year
- [ ] Genre co-occurrence heatmap
- [ ] Genome tag score distributions for sample movies
- [ ] Top-20 most rated movies, top-20 highest average rated movies (min 1000 ratings)

### Preprocessing Tasks (`scripts/preprocess.py`)

- [ ] **Filter:** Keep users with ≥ 20 ratings, movies with ≥ 10 ratings
- [ ] **Temporal split:**
    - Train: timestamp < 2018-01-01
    - Val: 2018-01-01 ≤ timestamp < 2018-07-01
    - Test: timestamp ≥ 2018-07-01
- [ ] **ID remapping:** Sparse userId/movieId → contiguous 0-indexed integers; save `id_maps.pkl`
- [ ] **Item features:** For each movie, build feature vector:
    - Genome scores (1128-d): from `genome-scores.csv`; impute missing with genre-mean
    - Genre one-hot (20-d): from `movies.csv`
    - Release year (1-d, normalized): extracted from title string
    - Save as `data/processed/item_features.parquet`
- [ ] **Negative sampling:** For each (user, pos_item) in train, sample 4 unrated items
- [ ] Save `train.parquet`, `val.parquet`, `test.parquet`

### Checkpoint ✅

```
data/processed/train.parquet
data/processed/val.parquet
data/processed/test.parquet
data/processed/item_features.parquet   # shape: (n_items, 1149)
data/processed/id_maps.pkl             # {'user': {orig→new}, 'item': {orig→new}}
```

---

## Phase 2 — Baseline Collaborative Filtering (Days 6–8)

**Goal:** Train SVD and ALS models. Establish quantitative baselines. All results in MLflow.

### Tasks

- [ ] Implement `app/models/collaborative.py`:
    - `SVDModel` wrapping scikit-surprise SVD
    - `ALSModel` wrapping `implicit` ALS
    - Both implement `BaseRecommender.recommend(user_id, n) → List[ItemScore]`
- [ ] Implement `app/utils/metrics.py`:
    - `ndcg_at_k(recommended, relevant, k)`
    - `precision_at_k(recommended, relevant, k)`
    - `recall_at_k(recommended, relevant, k)`
    - `catalog_coverage(all_recommended, n_items)`
- [ ] Write `training/train_cf.py`:
    - Grid search: SVD with n_factors ∈ {64, 128, 256}
    - Train ALS with factors=128
    - Log all runs to MLflow
    - Save best checkpoint to `checkpoints/cf_svd_128.pkl`
- [ ] Popularity baseline: recommend top-N globally popular items not seen by user
- [ ] Evaluate all models on val set; log NDCG@10, Precision@10, Recall@10, Coverage

### `notebooks/02_baseline_cf.ipynb`

- [ ] Prototype SVD training + evaluation inline
- [ ] Plot: NDCG@10 vs. n_factors
- [ ] Analyze: which users benefit most from CF? (by activity level)

### Checkpoint ✅

```
checkpoints/cf_svd_128.pkl
mlruns/                          # ≥ 5 logged runs
```

**Expected NDCG@10:** ~0.45–0.50

---

## Phase 3 — Content-Based Embedding Model (Days 9–11)

**Goal:** Train an item embedding model from metadata. Enable similarity lookup.

### Tasks

- [ ] Implement `app/models/content_based.py`:
    ```
    ItemEmbeddingMLP:
      Input: 1149-d (genome 1128 + genre 20 + year 1)
      → Linear(1149, 512) → ReLU → Dropout(0.3)
      → Linear(512, 256)  → ReLU → Dropout(0.2)
      → Linear(256, 128)  → L2Normalize
      → output: 128-d item embedding
    ```
- [ ] Training objective: **Contrastive loss** — items sharing ≥ 3 genres pulled together, dissimilar items pushed apart (margin = 1.0)
- [ ] Write `training/train_content.py`:
    - Build positive pairs (same genre cluster) and negative pairs
    - Train 30 epochs, Adam lr=1e-3
    - Log to MLflow
    - Save `checkpoints/content_emb_v1.pt`
- [ ] Implement `app/services/similarity_service.py`:
    - At startup: embed all items → matrix `E ∈ ℝ^(n_items × 128)`
    - `get_similar(movie_id, n) → List[ItemScore]` via cosine similarity
- [ ] `notebooks/03_content_based.ipynb`:
    - UMAP visualization of 128-d item embeddings (color by genre)
    - Qualitative check: nearest neighbors for 10 sample movies

### Checkpoint ✅

```
checkpoints/content_emb_v1.pt
```

**Sanity check:** Nearest neighbors of "The Godfather" should include "Goodfellas", "Scarface", not "Toy Story"

---

## Phase 4 — Hybrid Fusion (Days 12–14)

**Goal:** Combine CF and content-based signals. Demonstrate measurable improvement over both individual models.

### Tasks

- [ ] Implement `app/models/hybrid.py`:

    **Strategy A — Weighted Blend:**

    ```python
    score = α * cf_score + (1 - α) * cb_score
    # Grid search α ∈ {0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8}
    ```

    **Strategy B — Neural Fusion:**

    ```
    Input: [cf_score, cb_score, user_activity_bin (0-3), item_popularity_bin (0-3)]
    → Linear(4, 16) → ReLU
    → Linear(16, 1) → Sigmoid
    ```

- [ ] Write `training/train_hybrid.py`:
    - Evaluate Strategy A: find best α on val set
    - Train Strategy B: BPR loss, 20 epochs, log to MLflow
    - Compare both against CF-only baseline
    - Save best model to `checkpoints/hybrid_neural_v1.pt`

- [ ] Implement `app/services/recommender_service.py`:
    - `get_recommendations(user_id, n, strategy='hybrid_neural') → List[ItemScore]`
    - Handles both returning users and pseudo-vectors from cold start

- [ ] `notebooks/04_hybrid_fusion.ipynb`:
    - Bar chart: NDCG@10 across Popularity / CF / Content / Hybrid-A / Hybrid-B
    - Analysis: which movie types benefit most from content signal?

### Checkpoint ✅

```
checkpoints/hybrid_neural_v1.pt
```

**Expected NDCG@10 improvement:** +10–15% over CF baseline

---

## Phase 5 — Cold Start Module (Days 15–18)

**Goal:** Recommend meaningfully to brand new users with zero interaction history.

### Tasks

- [ ] Design 5 pairwise preference questions (already defined in PRD §5.5)
- [ ] Build synthetic training data:
    - For each user with ≥ 50 ratings, simulate their 5 quiz answers from their actual rating history
    - Target: their CF latent vector (128-d)
    - Result: dataset of ~100K (quiz_answers → user_vector) pairs
- [ ] Implement `app/models/cold_start.py`:
    ```
    ColdStartMLP:
      Input: 5-d preference vector (values: 0=A, 1=B, 0.5=neither)
      → Linear(5, 32) → ReLU
      → Linear(32, 128)
      → Pseudo user-vector (128-d)
    ```
- [ ] Write `training/train_cold_start.py`:
    - MSE loss between predicted and actual CF user vectors
    - 50 epochs, Adam lr=5e-4
    - Evaluate: NDCG@10 when using pseudo-vector vs. popularity fallback
    - Save `checkpoints/cold_start_mlp_v1.pt`
- [ ] Implement `app/services/cold_start_service.py`:
    - `get_quiz_questions() → List[QuizQuestion]`
    - `answers_to_vector(answers: List[float]) → np.ndarray`
    - `recommend_for_new_user(answers, n) → List[ItemScore]`
- [ ] `notebooks/05_cold_start.ipynb`:
    - Histogram: cosine similarity between pseudo-vectors and actual user vectors
    - Qualitative: for 5 sample quiz completions, show recommendations and assess quality

### Checkpoint ✅

```
checkpoints/cold_start_mlp_v1.pt
```

**Expected improvement:** ≥ +30% NDCG@10 over popularity fallback for cold users

---

## Phase 6 — Evaluation & Bias Audit (Days 19–21)

**Goal:** Rigorous offline evaluation. Produce publication-quality results table. Identify fairness gaps.

### Tasks

- [ ] Write `training/evaluate.py` — full evaluation suite on test set:
    - All models: Popularity, SVD, ALS, Content-Based, Hybrid-A, Hybrid-B
    - Metrics: NDCG@{5,10,20}, Precision@{5,10,20}, Recall@{5,10,20}, Coverage, Intra-list diversity
    - Output: `results/evaluation_results.csv`

- [ ] Bias audit (`app/evaluation/bias_audit.py`):
    - Split test users into: Power (>200 ratings), Regular (50–200), Casual (20–50)
    - Split items into: Head (top-10% popular), Torso (10–50%), Tail (bottom 50%)
    - Compute NDCG@10 per segment, per model
    - Output: `results/bias_audit.csv`
    - Plot: grouped bar chart (model × user_segment)

- [ ] Produce final results tables (Markdown) — paste into README

- [ ] Document findings: does the hybrid model improve or worsen tail-item coverage? Does cold start disproportionately recommend head items?

### Checkpoint ✅

```
results/evaluation_results.csv
results/bias_audit.csv
```

---

## Phase 7 — FastAPI Backend (Days 22–25)

**Goal:** Serving all models via a clean REST API. Sub-100ms p95 latency.

### Tasks

- [ ] Implement `app/core/config.py` using `pydantic-settings`
- [ ] Implement `app/core/startup.py`:
    - Load all 4 model checkpoints into memory
    - Load `item_features.parquet` and `id_maps.pkl`
    - Pre-compute top-100 recs for all users → in-memory dict
- [ ] Implement all route handlers in `app/api/v1/`:
    - `GET /recommend/{user_id}?n=10&strategy=hybrid_neural`
    - `POST /recommend/cold-start` with `ColdStartRequest` body
    - `GET /similar/{movie_id}?n=10`
    - `GET /movies?search=inception&limit=20`
    - `GET /movies/{movie_id}`
    - `GET /health`
    - `GET /metrics` — returns current offline eval scores
- [ ] Add CORS middleware for `http://localhost:3000`
- [ ] Add response caching headers
- [ ] Write integration tests for all endpoints (`tests/integration/`)
- [ ] Benchmark latency: `locust` or `httpx` async — target p95 < 100ms
- [ ] Write `Dockerfile` for backend

### API response example

```json
// GET /recommend/42?n=5
{
	"user_id": 42,
	"n_interactions": 87,
	"strategy": "hybrid_neural",
	"recommendations": [
		{
			"movie_id": 318,
			"title": "The Shawshank Redemption (1994)",
			"genres": ["Drama"],
			"predicted_score": 0.943,
			"explanation": "Highly rated by users with similar taste in Drama"
		}
	],
	"latency_ms": 34
}
```

### Checkpoint ✅

- All endpoints return 200 with correct schemas
- p95 latency < 100ms on local machine

---

## Phase 8 — Next.js Frontend (Days 26–29)

**Goal:** A polished, demo-ready UI that showcases all system capabilities.

### Tasks

- [ ] Set up `lib/api.ts` — typed fetch wrappers for all 5 backend endpoints
- [ ] Define shared TypeScript types in `lib/types.ts`

**Page: Home (`app/page.tsx`)**

- [ ] Hero section: project title, brief description, 3 CTA buttons (Try as Returning User / New User / Explore Movies)
- [ ] Live stats: total movies, users, ratings in dataset

**Page: Returning User (`app/recommend/[userId]/page.tsx`)**

- [ ] `UserSearchBar` — user ID input, on submit fetches recommendations
- [ ] `RecommendationGrid` — 10 movie cards with title, genres, predicted score
- [ ] Strategy toggle: switch between Hybrid / CF-only / Content-only and see recs change live

**Page: Cold Start (`app/cold-start/page.tsx`)**

- [ ] `PreferenceQuiz` — animated 5-step stepper with movie pair cards
- [ ] Each step: show two movie posters (or placeholder), user clicks their preference
- [ ] Progress bar, smooth slide animation between questions
- [ ] On completion: show `ResultsPanel` with top-10 recommendations

**Page: Movie Explorer (`app/movies/page.tsx`)**

- [ ] `MovieSearch` with 300ms debounce → `GET /movies?search=`
- [ ] Grid of `MovieCard` components
- [ ] Click movie → `/movies/{movieId}` detail page with similar movies

**Page: Model Comparison (`app/compare/page.tsx`)**

- [ ] Grouped bar chart (Recharts) — NDCG@10 across all models
- [ ] Table: full metrics breakdown (Precision, Recall, Coverage per model)

- [ ] Deploy frontend to Vercel (free tier)
- [ ] Update README with live demo link

### Checkpoint ✅

- All 4 pages functional
- Cold start quiz flow works end-to-end
- Deployed to Vercel

---

## Phase 9 — Polish & GitHub (Day 30)

**Goal:** CV-ready GitHub repository.

### Tasks

- [ ] Clean all notebooks — restart kernel, run all cells top-to-bottom
- [ ] Add docstrings to all public functions in `app/`
- [ ] Ensure `README.md` has updated results table with actual numbers
- [ ] Add `CONTRIBUTING.md` (brief)
- [ ] Add demo GIF to README (screen-record the Streamlit/Next.js UI, convert with `ffmpeg`)
- [ ] Tag release `v1.0.0` on GitHub
- [ ] Add project to CV:
    - Title, tech stack, 2-line description
    - Key metric: "improved NDCG@10 by X% over CF baseline"
    - GitHub link + live demo link

### Final Repo Checklist ✅

- [ ] `README.md` — clear setup instructions, results table, demo link
- [ ] `PRD.md` — complete
- [ ] `PHASES.md` — complete
- [ ] All notebooks run without errors
- [ ] `scripts/download_data.py` works from scratch
- [ ] `docker-compose up` starts both backend and frontend
- [ ] MLflow UI accessible at `localhost:5000`
- [ ] At least 15 MLflow runs logged

---

_HybridRec PHASES v1.0 — MovieLens 25M | IIT Kharagpur, 2025_
