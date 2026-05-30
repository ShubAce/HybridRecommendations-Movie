"""
app/models/cold_start.py
-------------------------
Cold Start module — handles brand new users with zero interaction history.

Approach: Preference Elicitation
  1. Present 5 pairwise movie comparisons to the new user
  2. User picks their preferred movie (or "neither") for each pair
  3. A small MLP maps the 5-dim answer vector → 128-d pseudo user vector
  4. The pseudo vector is fed directly into the hybrid scoring pipeline

Training:
  - For each existing user with >= 50 ratings, simulate their 5 quiz answers
    from their actual rating history
  - Target: their SVD latent vector (128-d)
  - Loss: MSE between predicted and actual user vectors
  - Result: ~100K (quiz_answers → user_vector) training examples

Quiz questions (5 pairwise comparisons):
  Each pair probes an orthogonal taste dimension so the 5 answers
  maximally discriminate user preferences in latent space.

  Q1: Dark Knight  vs  Before Sunrise    → Action/spectacle vs intimate drama
  Q2: Inception    vs  Forrest Gump      → Cerebral/complex vs emotional/simple
  Q3: Parasite     vs  Avengers: Endgame → World cinema     vs mainstream blockbuster
  Q4: Godfather    vs  La La Land        → Classic serious  vs modern musical
  Q5: Interstellar vs  When Harry Met Sally → Sci-Fi epic   vs romantic comedy

Answer encoding:
  0.0 = chose Movie A
  1.0 = chose Movie B
  0.5 = no preference / neither
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger("hybridrec.models.cold_start")


# ── Quiz definition ────────────────────────────────────────────────────────────

QUIZ_QUESTIONS: List[Dict] = [
    {
        "id": 1,
        "movie_a": {"movieId": 58559,  "title": "The Dark Knight (2008)",         "genres": "Action|Crime|Drama|IMAX"},
        "movie_b": {"movieId": 1091,   "title": "Before Sunrise (1995)",          "genres": "Drama|Romance"},
        "dimension": "Action/spectacle vs Intimate drama",
    },
    {
        "id": 2,
        "movie_a": {"movieId": 79132,  "title": "Inception (2010)",               "genres": "Action|Crime|Drama|Mystery|Sci-Fi|Thriller|IMAX"},
        "movie_b": {"movieId": 364,    "title": "Forrest Gump (1994)",             "genres": "Comedy|Drama|Romance|War"},
        "dimension": "Cerebral/complex vs Emotional/simple",
    },
    {
        "id": 3,
        "movie_a": {"movieId": 204898, "title": "Parasite (2019)",                "genres": "Comedy|Drama|Thriller"},
        "movie_b": {"movieId": 193593, "title": "Avengers: Endgame (2019)",       "genres": "Action|Adventure|Drama|Sci-Fi"},
        "dimension": "World cinema vs Mainstream blockbuster",
    },
    {
        "id": 4,
        "movie_a": {"movieId": 858,    "title": "The Godfather (1972)",           "genres": "Crime|Drama"},
        "movie_b": {"movieId": 134853, "title": "La La Land (2016)",              "genres": "Comedy|Drama|Musical|Romance"},
        "dimension": "Classic serious vs Modern musical",
    },
    {
        "id": 5,
        "movie_a": {"movieId": 109487, "title": "Interstellar (2014)",            "genres": "Sci-Fi|IMAX"},
        "movie_b": {"movieId": 1270,   "title": "When Harry Met Sally... (1989)", "genres": "Comedy|Romance"},
        "dimension": "Sci-Fi epic vs Romantic comedy",
    },
]

ANSWER_CHOICES = {
    0.0: "Movie A",
    0.5: "No preference",
    1.0: "Movie B",
}

INPUT_DIM  = 5    # one answer per question
OUTPUT_DIM = 128  # shared recommendation space used by the content model


# ── Cold Start MLP ─────────────────────────────────────────────────────────────

class ColdStartMLP(nn.Module):
    """
    Maps a 5-d preference vector → 128-d pseudo user vector.

    Architecture:
        Input (5) → Linear(32) → ReLU → Linear(128)

    Kept intentionally small — only 5 input features.
    Larger networks overfit on synthetic training data.
    """

    def __init__(self, input_dim: int = INPUT_DIM, output_dim: int = OUTPUT_DIM):
        super().__init__()
        self.input_dim  = input_dim
        self.output_dim = output_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (batch, 5) float tensor with values in {0.0, 0.5, 1.0}
        Returns:
            (batch, 128) pseudo user vectors (not normalised — matches SVD space)
        """
        return self.net(x)


# ── Synthetic training data builder ───────────────────────────────────────────

def simulate_quiz_answers(
    user_ratings: Dict[int, float],
    item2idx: Dict[int, int],
) -> Optional[np.ndarray]:
    """
    Simulate quiz answers for an existing user based on their actual ratings.

    For each question pair (A, B):
      - If user rated A >= 4.0 and B < 3.0  → answer = 0.0 (prefers A)
      - If user rated B >= 4.0 and A < 3.0  → answer = 1.0 (prefers B)
      - If user rated both >= 4.0            → answer = 0.5 (no preference)
      - If user rated neither or both low    → answer = 0.5 (no preference)

    Args:
        user_ratings : {internal_item_idx → rating}
        item2idx     : {original_movieId → internal_item_idx}

    Returns:
        np.ndarray of shape (5,) with values in {0.0, 0.5, 1.0}
        or None if user has no ratings for any quiz movies
    """
    answers = []
    has_any = False

    for q in QUIZ_QUESTIONS:
        orig_a = q["movie_a"]["movieId"]
        orig_b = q["movie_b"]["movieId"]

        idx_a = item2idx.get(orig_a)
        idx_b = item2idx.get(orig_b)

        rating_a = user_ratings.get(idx_a, None) if idx_a is not None else None
        rating_b = user_ratings.get(idx_b, None) if idx_b is not None else None

        if rating_a is not None or rating_b is not None:
            has_any = True

        if rating_a is not None and rating_b is not None:
            if rating_a >= 4.0 and rating_b < 3.0:
                answers.append(0.0)
            elif rating_b >= 4.0 and rating_a < 3.0:
                answers.append(1.0)
            else:
                answers.append(0.5)
        elif rating_a is not None:
            answers.append(0.0 if rating_a >= 4.0 else 0.5)
        elif rating_b is not None:
            answers.append(1.0 if rating_b >= 4.0 else 0.5)
        else:
            answers.append(0.5)   # no information → neutral

    if not has_any:
        return None

    return np.array(answers, dtype=np.float32)


def build_synthetic_dataset(
    train: "pd.DataFrame",
    svd_model,
    id_maps: Dict,
    min_ratings: int = 50,
    max_users: int = 150_000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build (X, y) dataset where:
        X : (n_samples, 5)   — simulated quiz answers
        y : (n_samples, 128) — actual SVD user latent vectors

    Args:
        train      : training DataFrame with [userId, movieId, rating, label]
        svd_model  : fitted SVDModel (provides user latent vectors)
        id_maps    : dict with item2idx
        min_ratings: min interactions per user to include
        max_users  : cap on users processed

    Returns:
        X, y as numpy float32 arrays
    """
    import pandas as pd

    logger.info("Building synthetic cold start dataset...")
    item2idx = id_maps["item2idx"]
    rng = np.random.default_rng(seed)

    pos = train[train["label"] == 1] if "label" in train.columns else train

    # Get users with enough ratings
    user_counts = pos.groupby("userId").size()
    eligible    = user_counts[user_counts >= min_ratings].index.tolist()

    if len(eligible) > max_users:
        eligible = rng.choice(eligible, size=max_users, replace=False).tolist()

    logger.info("Eligible users: %d (min_ratings=%d)", len(eligible), min_ratings)

    # Build per-user rating dict
    user_ratings_map = (
        pos.groupby("userId")
        .apply(lambda df: dict(zip(df["movieId"], df["rating"])))
        .to_dict()
    )

    X_list, y_list = [], []
    skipped = 0

    for uid in eligible:
        # Get SVD user vector
        user_vec = svd_model.get_user_vector(uid)
        if user_vec is None:
            skipped += 1
            continue

        # Simulate quiz answers
        user_ratings = user_ratings_map.get(uid, {})
        answers = simulate_quiz_answers(user_ratings, item2idx)
        if answers is None:
            skipped += 1
            continue

        X_list.append(answers)
        y_list.append(user_vec.astype(np.float32))

    logger.info(
        "Dataset built: %d samples  (skipped %d users)",
        len(X_list), skipped,
    )

    if not X_list:
        raise ValueError(
            "No training samples built. Check that SVD checkpoint is valid "
            "and quiz movie IDs exist in item2idx."
        )

    X = np.vstack(X_list).astype(np.float32)   # (n, 5)
    y = np.vstack(y_list).astype(np.float32)   # (n, 128)
    # Normalise targets to unit norm — makes the regression task easier
    from sklearn.preprocessing import normalize
    y = normalize(y, norm='l2', axis=1).astype(np.float32)
    return X, y


# ── Cold Start Model — inference wrapper ──────────────────────────────────────

class ColdStartModel:
    """
    Wraps a trained ColdStartMLP.
    Provides clean interface for:
      - Getting quiz questions (for the API / frontend)
      - Converting quiz answers → pseudo user vector
      - Generating top-N recommendations for new users
    """

    def __init__(self):
        self._mlp: Optional[ColdStartMLP] = None
        self._is_fitted = False

    def load_mlp(self, mlp: ColdStartMLP) -> None:
        self._mlp      = mlp
        self._is_fitted = True

    # ── Quiz interface ─────────────────────────────────────────────────────────

    @staticmethod
    def get_quiz_questions() -> List[Dict]:
        """Return the 5 quiz questions for the frontend."""
        return QUIZ_QUESTIONS

    # ── Inference ─────────────────────────────────────────────────────────────

    def answers_to_vector(self, answers: List[float]) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("ColdStartModel not fitted.")
        if len(answers) != INPUT_DIM:
            raise ValueError(f"Expected {INPUT_DIM} answers, got {len(answers)}")
        x = torch.tensor(answers, dtype=torch.float32).unsqueeze(0)
        self._mlp.eval()
        with torch.no_grad():
            vec = self._mlp(x).squeeze(0).numpy()
        # L2 normalise so it's in the same space as CB embeddings
        norm = np.linalg.norm(vec)
        return vec / (norm + 1e-8)
    def recommend_for_new_user(
        self,
        answers: List[float],
        hybrid_model,
        n: int = 10,
        seen_items: Optional[set] = None,
    ) -> List:
        """
        Full pipeline: quiz answers → pseudo vector → top-N recommendations.

        Args:
            answers      : List[float] of length 5
            hybrid_model : WeightedHybridModel or NeuralHybridModel
                           (needs cb model attached for scoring)
            n            : number of recommendations
            seen_items   : items to exclude

        Returns:
            List[ItemScore]
        """
        pseudo_vec = self.answers_to_vector(answers)

        # Use content-based scoring with the pseudo vector
        cb_model = hybrid_model._cb_model
        if cb_model is None:
            raise RuntimeError("Hybrid model has no CB model attached.")

        return cb_model.score_items_for_user_vector(
            pseudo_vec, seen_items=seen_items, n=n
        )

    # ── Save / Load ────────────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        if self._mlp is None:
            raise RuntimeError("ColdStartModel has no MLP to save.")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "mlp_state_dict": self._mlp.state_dict(),
                "input_dim":      self._mlp.input_dim,
                "output_dim":     self._mlp.output_dim,
            },
            path,
        )
        logger.info("Saved ColdStartModel → %s", path)

    @classmethod
    def load(cls, path: Path) -> "ColdStartModel":
        data = torch.load(path, map_location="cpu")
        mlp  = ColdStartMLP(
            input_dim=data["input_dim"],
            output_dim=data["output_dim"],
        )
        mlp.load_state_dict(data["mlp_state_dict"])
        mlp.eval()
        m = cls()
        m.load_mlp(mlp)
        logger.info("Loaded ColdStartModel from %s", path)
        return m