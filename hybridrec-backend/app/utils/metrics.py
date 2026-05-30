"""
app/utils/metrics.py
--------------------
Evaluation metrics for recommender systems.
All functions are pure — no side effects, no I/O.

Metrics implemented:
  - NDCG@K  (Normalised Discounted Cumulative Gain)
  - Precision@K
  - Recall@K
  - Catalog Coverage
  - Intra-List Diversity (mean pairwise cosine distance)
"""

from typing import Dict, List, Optional, Set
import numpy as np


# ── NDCG@K ────────────────────────────────────────────────────────────────────

def ndcg_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """
    Compute NDCG@K for a single user.

    Args:
        recommended : Ordered list of item indices (top-K, position 0 = best).
        relevant    : Set of truly relevant item indices (e.g. rated >= 4.0 in test).
        k           : Cutoff.

    Returns:
        NDCG@K in [0, 1].
    """
    if not relevant:
        return 0.0

    recommended = recommended[:k]

    # DCG
    dcg = sum(
        1.0 / np.log2(i + 2)        # i+2 because i is 0-indexed
        for i, item in enumerate(recommended)
        if item in relevant
    )

    # Ideal DCG — best possible ordering
    ideal_len = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_len))

    return dcg / idcg if idcg > 0 else 0.0


# ── Precision@K ───────────────────────────────────────────────────────────────

def precision_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """Fraction of top-K recommendations that are relevant."""
    if not recommended or k == 0:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / k


# ── Recall@K ─────────────────────────────────────────────────────────────────

def recall_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """Fraction of relevant items that appear in top-K recommendations."""
    if not relevant:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / len(relevant)


# ── Catalog Coverage ──────────────────────────────────────────────────────────

def catalog_coverage(all_recommended: List[List[int]], n_items: int) -> float:
    """
    Fraction of the total item catalog that appears in at least one recommendation list.

    Args:
        all_recommended : List of recommendation lists (one per user).
        n_items         : Total number of items in the catalog.

    Returns:
        Coverage in [0, 1].
    """
    if n_items == 0:
        return 0.0
    unique_items: Set[int] = set()
    for recs in all_recommended:
        unique_items.update(recs)
    return len(unique_items) / n_items


# ── Intra-List Diversity ──────────────────────────────────────────────────────

def intra_list_diversity(
    recommended: List[int],
    item_features: np.ndarray,
    k: int,
) -> float:
    """
    Mean pairwise cosine distance between top-K recommended items.
    Higher = more diverse.

    Args:
        recommended   : Ordered list of item indices.
        item_features : (n_items × d) numpy array of item feature vectors.
        k             : Cutoff.

    Returns:
        Mean pairwise cosine distance in [0, 1].
    """
    recs = recommended[:k]
    if len(recs) < 2:
        return 0.0

    vecs = item_features[recs]  # (k × d)

    # L2 normalise
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-8, norms)
    vecs_norm = vecs / norms

    # Cosine similarity matrix
    sim_matrix = vecs_norm @ vecs_norm.T  # (k × k)

    # Mean pairwise distance = 1 - mean similarity (excluding diagonal)
    n = len(recs)
    total_sim = (sim_matrix.sum() - np.trace(sim_matrix)) / (n * (n - 1))
    return float(1.0 - total_sim)


# ── Batch evaluation ──────────────────────────────────────────────────────────

def evaluate_at_k(
    recommendations: Dict[int, List[int]],
    ground_truth: Dict[int, Set[int]],
    k: int,
    n_items: Optional[int] = None,
    item_features: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute all metrics for a dict of {user_id → recommended_item_list}.

    Args:
        recommendations : {user_idx → top-N item indices (ordered)}
        ground_truth    : {user_idx → set of relevant item indices}
        k               : Cutoff for all metrics
        n_items         : Total catalog size (for coverage). Optional.
        item_features   : (n_items × d) array (for diversity). Optional.

    Returns:
        Dict with keys: ndcg, precision, recall, coverage (opt), diversity (opt)
    """
    ndcg_scores, prec_scores, rec_scores = [], [], []

    for user_id, recs in recommendations.items():
        relevant = ground_truth.get(user_id, set())
        if not relevant:
            continue
        ndcg_scores.append(ndcg_at_k(recs, relevant, k))
        prec_scores.append(precision_at_k(recs, relevant, k))
        rec_scores.append(recall_at_k(recs, relevant, k))

    results: Dict[str, float] = {
        f"ndcg@{k}":      float(np.mean(ndcg_scores))      if ndcg_scores else 0.0,
        f"precision@{k}": float(np.mean(prec_scores))      if prec_scores else 0.0,
        f"recall@{k}":    float(np.mean(rec_scores))        if rec_scores else 0.0,
    }

    if n_items is not None:
        all_recs = list(recommendations.values())
        results[f"coverage@{k}"] = catalog_coverage(
            [r[:k] for r in all_recs], n_items
        )

    if item_features is not None:
        div_scores = [
            intra_list_diversity(recs, item_features, k)
            for recs in recommendations.values()
        ]
        results[f"diversity@{k}"] = float(np.mean(div_scores)) if div_scores else 0.0

    return results


def evaluate_all_k(
    recommendations: Dict[int, List[int]],
    ground_truth: Dict[int, Set[int]],
    ks: List[int] = [5, 10, 20],
    n_items: Optional[int] = None,
    item_features: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Evaluate at multiple K values and return a flat dict."""
    all_results = {}
    for k in ks:
        all_results.update(
            evaluate_at_k(recommendations, ground_truth, k, n_items, item_features)
        )
    return all_results