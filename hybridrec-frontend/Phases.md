# HybridRec Frontend — Phases & UI Specification

> **Stack:** Next.js 14 (App Router) · TypeScript · Tailwind CSS · Shadcn/ui · Recharts · SWR

---

## Overview

| Phase | Name                                   | Duration | Status |
| ----- | -------------------------------------- | -------- | ------ |
| 8.0   | Project Setup                          | Day 1    | ⬜     |
| 8.1   | Shared Layout & Design System          | Day 1    | ⬜     |
| 8.2   | Home Page                              | Day 2    | ⬜     |
| 8.3   | Returning User — Recommendations Page | Day 2–3 | ⬜     |
| 8.4   | Cold Start — Preference Quiz          | Day 3–4 | ⬜     |
| 8.5   | Movie Explorer                         | Day 4    | ⬜     |
| 8.6   | Model Comparison Dashboard             | Day 5    | ⬜     |
| 8.7   | Polish & Deploy                        | Day 5    | ⬜     |

---

## API Base URL

```
# .env.local
NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1
```

All fetch calls use this base. For production point to your deployed FastAPI URL.

---

## Phase 8.0 — Project Setup (Day 1)

### Commands

```bash
npx create-next-app@latest hybridrec-frontend \
  --typescript --tailwind --eslint --app --src-dir --import-alias "@/*"

cd hybridrec-frontend

# Shadcn/ui
npx shadcn@latest init
npx shadcn@latest add button card badge skeleton separator

# Data fetching + charts
npm install swr recharts
npm install lucide-react
```

### File structure to create

```
hybridrec-frontend/
├── src/
│   ├── app/
│   │   ├── layout.tsx
│   │   ├── page.tsx                    ← Home
│   │   ├── globals.css
│   │   ├── recommend/[userId]/
│   │   │   └── page.tsx                ← Returning user recs
│   │   ├── cold-start/
│   │   │   └── page.tsx                ← Quiz flow
│   │   ├── movies/
│   │   │   ├── page.tsx                ← Movie explorer
│   │   │   └── [movieId]/
│   │   │       └── page.tsx            ← Movie detail
│   │   └── compare/
│   │       └── page.tsx                ← Model comparison
│   ├── components/
│   │   ├── layout/
│   │   │   └── Navbar.tsx
│   │   ├── recommend/
│   │   │   ├── RecommendationCard.tsx
│   │   │   ├── RecommendationGrid.tsx
│   │   │   └── StrategyToggle.tsx
│   │   ├── cold-start/
│   │   │   ├── PreferenceQuiz.tsx
│   │   │   ├── MoviePairCard.tsx
│   │   │   └── QuizResults.tsx
│   │   ├── movies/
│   │   │   ├── MovieCard.tsx
│   │   │   ├── MovieSearch.tsx
│   │   │   └── SimilarMovies.tsx
│   │   └── shared/
│   │       ├── ScoreBadge.tsx
│   │       ├── GenreBadge.tsx
│   │       └── LoadingGrid.tsx
│   ├── lib/
│   │   ├── api.ts                      ← All fetch wrappers
│   │   ├── types.ts                    ← TypeScript interfaces
│   │   └── utils.ts                    ← helpers
│   └── hooks/
│       ├── useRecommendations.ts
│       ├── useSimilarMovies.ts
│       └── useColdStart.ts
└── .env.local
```

### Checkpoint ✅

```bash
npm run dev   # should open on localhost:3000 with default Next.js page
```

---

## Phase 8.1 — Shared Layout & Design System (Day 1)

### `src/lib/types.ts`

```typescript
export interface Movie {
  movie_id: number;
  original_id: number | null;
  title: string;
  genres: string[];
  release_year: number | null;
  predicted_score?: number;
}

export interface RecommendResponse {
  user_id: number;
  n_interactions: number | null;
  strategy: string;
  recommendations: Movie[];
  latency_ms: number;
}

export interface ColdStartResponse {
  recommendations: Movie[];
  pseudo_vector_norm: number | null;
  fallback: boolean;
  latency_ms: number;
}

export interface QuizQuestion {
  id: number;
  movie_a: { movieId: number; title: string; genres: string };
  movie_b: { movieId: number; title: string; genres: string };
  dimension: string;
}

export interface HealthResponse {
  status: string;
  models_loaded: string[];
  n_users: number;
  n_items: number;
  strategies: string[];
}

export type Strategy =
  | "hybrid_neural"
  | "hybrid_weighted"
  | "cf_only"
  | "popularity";
```

### `src/lib/api.ts`

```typescript
const BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000/api/v1";

async function apiFetch<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) throw new Error(`API error ${res.status}: ${path}`);
  return res.json();
}

export const api = {
  health: () => apiFetch<HealthResponse>("/health"),

  recommend: (userId: number, n = 10, strategy = "hybrid_neural") =>
    apiFetch<RecommendResponse>(
      `/recommend/${userId}?n=${n}&strategy=${strategy}`
    ),

  coldStartQuestions: () =>
    apiFetch<{ questions: QuizQuestion[]; total: number }>(
      "/recommend/cold-start/questions"
    ),

  coldStart: (preferences: number[], n = 10) =>
    apiFetch<ColdStartResponse>("/recommend/cold-start", {
      method: "POST",
      body: JSON.stringify({ preferences, n }),
    }),

  similar: (movieId: number, n = 10) =>
    apiFetch<{ similar: Movie[]; latency_ms: number }>(
      `/similar/${movieId}?n=${n}`
    ),

  movies: (search?: string, limit = 20) =>
    apiFetch<{ movies: Movie[]; count: number }>(
      `/movies?${search ? `search=${encodeURIComponent(search)}&` : ""}limit=${limit}`
    ),

  movie: (movieId: number) => apiFetch<Movie>(`/movies/${movieId}`),

  metrics: () => apiFetch<{ models: Record<string, Record<string, number>> }>("/metrics"),
};
```

### Navbar UI spec

```
┌─────────────────────────────────────────────────────────────────┐
│  🎬 HybridRec          Home  Discover  Movies  Compare         │
│  [dark logo left]       [nav links center]          [GitHub →] │
└─────────────────────────────────────────────────────────────────┘
```

- Background: `bg-slate-900` with subtle bottom border
- Logo: film clapperboard emoji + "HybridRec" in white bold
- Nav links: white text, hover underline animation
- Active link: white with bottom border indicator
- GitHub button: outline variant, top right

---

## Phase 8.2 — Home Page (Day 2)

### Route: `/`

### UI Layout

```
┌─────────────────────────────────────────────────────────────────┐
│  NAVBAR                                                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│              🎬  HybridRec                                      │
│    Personalised Movie Recommendations                           │
│    Hybrid CF + Content-Based · Cold Start · MovieLens 25M      │
│                                                                 │
│   [Try as Returning User]  [New User Quiz]  [Explore Movies]   │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│   STATS ROW                                                     │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐       │
│  │ 25M      │  │ 62,423   │  │ 150,500  │  │ 4 Models │       │
│  │ Ratings  │  │ Movies   │  │ Users    │  │ Live     │       │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘       │
├─────────────────────────────────────────────────────────────────┤
│   HOW IT WORKS  (3 columns)                                     │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐           │
│  │ 🤝 CF        │ │ 🎭 Content   │ │ 🆕 Cold Start│           │
│  │ SVD matrix   │ │ Genome tag   │ │ 5 preference │           │
│  │ factorization│ │ embeddings   │ │ questions    │           │
│  └──────────────┘ └──────────────┘ └──────────────┘           │
└─────────────────────────────────────────────────────────────────┘
```

### Design details

- **Hero background:** dark gradient `from-slate-900 via-slate-800 to-slate-900`
- **Hero text:** large white heading, subtitle in `text-slate-400`
- **CTA buttons:**
  - Primary: `bg-violet-600 hover:bg-violet-700` — "Try as Returning User"
  - Secondary: `bg-emerald-600 hover:bg-emerald-700` — "New User Quiz"
  - Outline: white border — "Explore Movies"
- **Stats cards:** `bg-slate-800` with colored number (`text-violet-400`)
- **How it works cards:** `bg-slate-800` with emoji icon, title, description

---

## Phase 8.3 — Returning User Page (Day 2–3)

### Route: `/recommend/[userId]`

### UI Layout

```
┌─────────────────────────────────────────────────────────────────┐
│  NAVBAR                                                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Recommendations for User #42                                   │
│  [501 movies rated]   Strategy: [Hybrid Neural ▼]              │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ SEARCH USER ID:  [___42___]  [Get Recommendations →]     │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
│  Strategy toggle:                                               │
│  [Hybrid Neural] [Hybrid Weighted] [CF Only] [Popularity]      │
│                                                                 │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐         │
│  │ 🎬       │ │ 🎬       │ │ 🎬       │ │ 🎬       │         │
│  │ Movie    │ │ Movie    │ │ Movie    │ │ Movie    │         │
│  │ Title    │ │ Title    │ │ Title    │ │ Title    │         │
│  │          │ │          │ │          │ │          │         │
│  │ Drama    │ │ Action   │ │ Sci-Fi   │ │ Comedy   │         │
│  │ 2001     │ │ 1999     │ │ 2010     │ │ 2005     │         │
│  │ ★ 0.94  │ │ ★ 0.91  │ │ ★ 0.88  │ │ ★ 0.85  │         │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘         │
│                                                                 │
│  [4 more rows of 4 cards = 16 total]                           │
│                                                                 │
│  ⚡ Generated in 47ms · hybrid_neural strategy                 │
└─────────────────────────────────────────────────────────────────┘
```

### RecommendationCard design

```
┌─────────────────────────┐
│  🎬  [film icon]        │
│                         │
│  Spirited Away          │
│  (2001)                 │
│                         │
│  [Animation] [Fantasy]  │
│                         │
│  ████████░░  0.94       │
│  Score                  │
└─────────────────────────┘
```

- Card: `bg-slate-800 rounded-xl p-4 hover:bg-slate-700 transition cursor-pointer`
- Genre badges: small pills, color-coded by genre (Drama=blue, Action=red, etc.)
- Score bar: thin progress bar in violet, score number right-aligned
- On hover: slight scale transform, show "Find Similar →" button
- On click: navigate to `/movies/[movieId]`

### Strategy toggle

- Pill-style toggle buttons in a row
- Active: `bg-violet-600 text-white`
- Inactive: `bg-slate-700 text-slate-300 hover:bg-slate-600`
- Switching strategy re-fetches with SWR and shows skeleton loading

---

## Phase 8.4 — Cold Start Quiz Page (Day 3–4)

### Route: `/cold-start`

### UI Layout — Step view (one question at a time)

```
┌─────────────────────────────────────────────────────────────────┐
│  NAVBAR                                                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  🆕 New User? Find your movies.                                 │
│  Answer 5 quick questions to get personalised recommendations   │
│                                                                 │
│  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  Step 2 of 5                 │
│  [████████░░░░░░░░░░░░░░░░░░░░░░]  40%                         │
│                                                                 │
│  Which would you rather watch?                                  │
│  Dimension: Cerebral/complex vs Emotional/simple               │
│                                                                 │
│  ┌──────────────────────┐    ┌──────────────────────┐         │
│  │                      │    │                      │         │
│  │  🎬 Inception        │    │  🎬 Forrest Gump     │         │
│  │  (2010)              │    │  (1994)              │         │
│  │  Action · Sci-Fi     │    │  Comedy · Drama      │         │
│  │  · Mystery           │    │  · Romance · War     │         │
│  │                      │    │                      │         │
│  │  [ Choose this ]     │    │  [ Choose this ]     │         │
│  └──────────────────────┘    └──────────────────────┘         │
│                                                                 │
│              [ Neither / No preference ]                        │
│                                                                 │
│  ← Back                                          Skip →        │
└─────────────────────────────────────────────────────────────────┘
```

### Results view (after question 5)

```
┌─────────────────────────────────────────────────────────────────┐
│  ✨ Your personalised recommendations are ready!                │
│                                                                 │
│  Based on your preferences:                                     │
│  Q1: Dark Knight  Q2: Inception  Q3: —  Q4: Godfather  Q5: —  │
│                                                                 │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐         │
│  │  Movie   │ │  Movie   │ │  Movie   │ │  Movie   │         │
│  │  cards   │ │  cards   │ │  cards   │ │  cards   │         │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘         │
│                                                                 │
│  [🔄 Retake Quiz]          [Browse All Movies →]               │
└─────────────────────────────────────────────────────────────────┘
```

### Design details

- **Movie pair cards:** `bg-slate-800 rounded-2xl p-6` with large film icon
- **Choose button:** full-width, `bg-violet-600 hover:bg-violet-500`
- **Neither button:** subtle text button, `text-slate-400 hover:text-white`
- **Selected state:** card gets `ring-2 ring-violet-500 bg-slate-700`
- **Progress bar:** animated fill, `bg-violet-600`
- **Slide animation:** cards slide in from right on next question
- **Loading state:** skeleton cards while fetching results

### `useColdStart` hook state machine

```typescript
type QuizState =
  | { step: "loading" }
  | { step: "question"; questionIndex: number; answers: number[] }
  | { step: "fetching" }
  | { step: "results"; recommendations: Movie[]; answers: number[] }
  | { step: "error"; message: string };
```

---

## Phase 8.5 — Movie Explorer (Day 4)

### Route: `/movies`

```
┌─────────────────────────────────────────────────────────────────┐
│  NAVBAR                                                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  🔍 Movie Explorer                                              │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │ 🔍  Search movies...                                    │  │
│  └─────────────────────────────────────────────────────────┘  │
│                                                                 │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐         │
│  │  Movie   │ │  Movie   │ │  Movie   │ │  Movie   │         │
│  │  Card    │ │  Card    │ │  Card    │ │  Card    │         │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘         │
│  [4 rows × 4 = 20 results]                                     │
│                                                                 │
│  [Load more]                                                    │
└─────────────────────────────────────────────────────────────────┘
```

### Route: `/movies/[movieId]`

```
┌─────────────────────────────────────────────────────────────────┐
│  NAVBAR                                                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ← Back to Movies                                              │
│                                                                 │
│  🎬 Spirited Away (2001)                                        │
│  [Animation] [Adventure] [Fantasy]                             │
│  Released: 2001                                                 │
│                                                                 │
│  ─────────────────────────────────────────────                 │
│  Similar Movies                                                 │
│  ─────────────────────────────────────────────                 │
│                                                                 │
│  ← [card] [card] [card] [card] [card] [card] →                 │
│     (horizontal scroll carousel)                               │
└─────────────────────────────────────────────────────────────────┘
```

### Design details

- **Search:** debounced 300ms, auto-triggers on type
- **Movie grid:** responsive — 1 col mobile, 2 tablet, 4 desktop
- **Similar movies:** horizontal scroll with left/right arrow buttons
- **Carousel:** `overflow-x-auto flex gap-4` with scroll snap

---

## Phase 8.6 — Model Comparison Dashboard (Day 5)

### Route: `/compare`

```
┌─────────────────────────────────────────────────────────────────┐
│  NAVBAR                                                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  📊 Model Performance Dashboard                                 │
│  Live evaluation results from the test set                     │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  NDCG@K Comparison (Recharts grouped bar chart)          │  │
│  │                                                          │  │
│  │  0.08 ┤                                                  │  │
│  │  0.06 ┤    ████                                         │  │
│  │  0.04 ┤    ████ ████ ████ ████                          │  │
│  │  0.02 ┤    ████ ████ ████ ████ ████ ████               │  │
│  │  0.00 └────────────────────────────────                 │  │
│  │         NDCG@5    NDCG@10   NDCG@20                     │  │
│  │  [Popularity] [SVD] [Hybrid Weighted] [Hybrid Neural]   │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Full Metrics Table                                      │  │
│  │  Model          NDCG@10  Prec@10  Rec@10  Coverage      │  │
│  │  ─────────────────────────────────────────────────       │  │
│  │  Hybrid Neural  0.0525   0.0440   0.0286   8.68%  ★best │  │
│  │  SVD (CF)       0.0517   0.0420   0.0318   8.36%        │  │
│  │  ...                                                     │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Key Findings                                            │  │
│  │  ✅ Hybrid model achieves 7.9x higher catalog coverage   │  │
│  │  ✅ Power users benefit most from personalisation        │  │
│  │  ✅ Content signal helps discover tail items             │  │
│  │  ✅ Cold start provides recs with zero interaction history│  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### Chart details

- **Library:** Recharts `GroupedBarChart`
- **Colors:** violet, emerald, amber, rose for 4 models
- **Tooltip:** shows exact metric value on hover
- **Legend:** colored squares with model names below chart
- **Table:** striped rows, best value highlighted in green, worst in red

---

## Phase 8.7 — Polish & Deploy (Day 5)

### Responsive breakpoints

```
Mobile  : 1 column cards, hamburger nav, full-width buttons
Tablet  : 2 column cards, condensed nav
Desktop : 4 column cards, full nav
```

### Loading states — every page needs these

```typescript
// Use Shadcn Skeleton for all loading states
<div className="grid grid-cols-4 gap-4">
  {Array.from({ length: 8 }).map((_, i) => (
    <Skeleton key={i} className="h-48 w-full rounded-xl" />
  ))}
</div>
```

### Error states

```typescript
// Every API call needs an error boundary
if (error) return (
  <div className="text-center py-20">
    <p className="text-slate-400">Failed to load recommendations.</p>
    <Button onClick={() => mutate()} className="mt-4">Retry</Button>
  </div>
);
```

### Deploy to Vercel

```bash
# From hybridrec-frontend/
npx vercel

# Set environment variable in Vercel dashboard:
# NEXT_PUBLIC_API_URL = https://your-fastapi-url.com/api/v1
```

### Final checklist before deploy

- [ ] All pages have loading skeletons
- [ ] All API errors show user-friendly messages
- [ ] Mobile responsive on all pages
- [ ] Quiz animation works on mobile
- [ ] `/compare` chart renders correctly
- [ ] `NEXT_PUBLIC_API_URL` set in Vercel env vars
- [ ] Backend CORS updated to allow Vercel domain

---

## Color Reference

```
Background:     slate-900  (#0f172a)
Card bg:        slate-800  (#1e293b)
Card hover:     slate-700  (#334155)
Primary:        violet-600 (#7c3aed)
Primary hover:  violet-500 (#8b5cf6)
Success:        emerald-500 (#10b981)
Warning:        amber-500  (#f59e0b)
Text primary:   white
Text secondary: slate-400  (#94a3b8)
Border:         slate-700  (#334155)
```

---

## Genre Color Map

```typescript
export const GENRE_COLORS: Record<string, string> = {
  Action:      "bg-red-900 text-red-300",
  Adventure:   "bg-orange-900 text-orange-300",
  Animation:   "bg-yellow-900 text-yellow-300",
  Comedy:      "bg-green-900 text-green-300",
  Crime:       "bg-zinc-800 text-zinc-300",
  Documentary: "bg-cyan-900 text-cyan-300",
  Drama:       "bg-blue-900 text-blue-300",
  Fantasy:     "bg-purple-900 text-purple-300",
  Horror:      "bg-rose-900 text-rose-300",
  Musical:     "bg-pink-900 text-pink-300",
  Romance:     "bg-pink-900 text-pink-300",
  "Sci-Fi":    "bg-indigo-900 text-indigo-300",
  Thriller:    "bg-slate-700 text-slate-300",
  War:         "bg-stone-800 text-stone-300",
  Western:     "bg-amber-900 text-amber-300",
};
```

---

*HybridRec Frontend PHASES v1.0 — Next.js 14 · IIT Kharagpur 2025*
