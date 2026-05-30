"""
app/core/startup.py
--------------------
Loads all model checkpoints and data into memory at startup.
Called once from main.py lifespan event.
"""

import asyncio
import logging
import pickle
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger("hybridrec.startup")

_state = {
    "cf_model":        None,
    "cb_model":        None,
    "hybrid_weighted": None,
    "hybrid_neural":   None,
    "cold_start":      None,
    "popularity":      None,
    "item_features":   None,
    "id_maps":         None,
    "rec_cache":       {},
    "user_activity":   {},
    "item_popularity": {},
    "movies_df":       None,
}


async def load_models() -> None:
    from app.core.config import settings

    logger.info("Starting model loading sequence...")

    _load_core_assets(settings)
    _init_services()

    asyncio.create_task(_load_background_assets(settings))
    logger.info("Core startup complete; background loading scheduled.")


def _load_core_assets(settings) -> None:
    # ── ID maps ───────────────────────────────────────────────────────────────
    if Path(settings.id_maps_path).exists():
        with open(settings.id_maps_path, "rb") as f:
            _state["id_maps"] = pickle.load(f)
        logger.info("Loaded id_maps: %d users, %d items",
                    len(_state["id_maps"]["user2idx"]),
                    len(_state["id_maps"]["item2idx"]))

    # ── Movies metadata ────────────────────────────────────────────────────────
    movies_path = Path("data/raw/movies.csv")
    if movies_path.exists():
        _state["movies_df"] = pd.read_csv(movies_path)
        logger.info("Loaded movies.csv: %d movies", len(_state["movies_df"]))

    # ── Popularity baseline ───────────────────────────────────────────────────
    _load_popularity(Path(settings.cf_checkpoint_path).parent / "popularity_baseline.pkl")


async def _load_background_assets(settings) -> None:
    try:
        await asyncio.to_thread(_load_background_assets_sync, settings)
        _init_services()
        logger.info("Background model loading complete.")
    except Exception as e:
        logger.error("Background model loading failed: %s", e)


def _load_background_assets_sync(settings) -> None:
    # ── Item features ──────────────────────────────────────────────────────────
    if Path(settings.item_features_path).exists():
        _state["item_features"] = pd.read_parquet(settings.item_features_path)
        logger.info("Loaded item_features: shape=%s", _state["item_features"].shape)

    # ── Train interactions for activity maps ───────────────────────────────────
    train_path = Path(settings.train_path)
    if train_path.exists():
        logger.info("Loading train.parquet for activity maps...")
        train = pd.read_parquet(train_path)
        pos   = train[train["label"] == 1] if "label" in train.columns else train
        _state["user_activity"]   = pos.groupby("userId").size().to_dict()
        _state["item_popularity"] = pos.groupby("movieId").size().to_dict()
        logger.info("Built activity maps: %d users, %d items",
                    len(_state["user_activity"]), len(_state["item_popularity"]))
        from app.data.user_store import build_user_index
        build_user_index(train)
        del train, pos

    # ── SVD ───────────────────────────────────────────────────────────────────
    _load_svd(Path(settings.cf_checkpoint_path))

    # ── Content-based ─────────────────────────────────────────────────────────
    _load_content(Path(settings.content_checkpoint_path))

    # ── Hybrid models ─────────────────────────────────────────────────────────
    _load_hybrid(
        Path(settings.cf_checkpoint_path).parent / "hybrid_weighted_best.pkl",
        Path(settings.hybrid_checkpoint_path),
    )

    # ── Cold start ────────────────────────────────────────────────────────────
    _load_cold_start(Path(settings.cold_start_checkpoint_path))

    # ── Initialise services ───────────────────────────────────────────────────
    _init_services()

    logger.info("Startup complete. Loaded: %s", _loaded_summary())


def _load_popularity(path: Path) -> None:
    if not path.exists():
        logger.warning("popularity_baseline.pkl not found")
        return
    try:
        from app.models.collaborative import PopularityModel
        _state["popularity"] = PopularityModel.load(path)
        logger.info("Loaded PopularityModel")
    except Exception as e:
        logger.error("Failed to load PopularityModel: %s", e)


def _load_svd(path: Path) -> None:
    if not path.exists():
        logger.warning("SVD checkpoint not found: %s", path)
        return
    try:
        from app.models.collaborative import SVDModel
        _state["cf_model"] = SVDModel.load(path)
        logger.info("Loaded SVDModel (n_factors=%d)", _state["cf_model"].n_factors)
    except Exception as e:
        logger.error("Failed to load SVDModel: %s", e)


def _load_content(path: Path) -> None:
    if not path.exists():
        logger.warning("Content-based checkpoint not found: %s", path)
        return
    try:
        from app.models.content_based import ContentBasedModel
        _state["cb_model"] = ContentBasedModel.load(path)
        logger.info("Loaded ContentBasedModel (n_items=%d)", _state["cb_model"].n_items)
    except Exception as e:
        logger.error("Failed to load ContentBasedModel: %s", e)


def _load_hybrid(weighted_path: Path, neural_path: Path) -> None:
    svd = _state["cf_model"]
    cb  = _state["cb_model"]
    ua  = _state["user_activity"]
    ip  = _state["item_popularity"]

    if svd is None or cb is None:
        logger.warning("SVD or CB not loaded — skipping hybrid models")
        return

    if weighted_path.exists():
        try:
            from app.models.hybrid import WeightedHybridModel
            w = WeightedHybridModel.load(weighted_path)
            w.init(svd, cb, ua, ip)
            _state["hybrid_weighted"] = w
            logger.info("Loaded WeightedHybridModel (alpha=%.1f)", w.alpha)
        except Exception as e:
            logger.error("Failed to load WeightedHybridModel: %s", e)

    if neural_path.exists():
        try:
            from app.models.hybrid import NeuralHybridModel
            n = NeuralHybridModel.load(neural_path)
            n.init(svd, cb, ua, ip, mlp=n._mlp)
            _state["hybrid_neural"] = n
            logger.info("Loaded NeuralHybridModel")
        except Exception as e:
            logger.error("Failed to load NeuralHybridModel: %s", e)


def _load_cold_start(path: Path) -> None:
    if not path.exists():
        logger.warning("Cold start checkpoint not found: %s", path)
        return
    try:
        from app.models.cold_start import ColdStartModel
        _state["cold_start"] = ColdStartModel.load(path)
        logger.info("Loaded ColdStartModel")
    except Exception as e:
        logger.error("Failed to load ColdStartModel: %s", e)


def _init_services() -> None:
    """Wire loaded models into service singletons."""
    from app.services import recommender_service, cold_start_service, similarity_service

    recommender_service.init(
        cf_model        = _state["cf_model"],
        cb_model        = _state["cb_model"],
        hybrid_weighted = _state["hybrid_weighted"],
        hybrid_neural   = _state["hybrid_neural"],
        popularity      = _state["popularity"],
        user_activity   = _state["user_activity"],
        item_popularity = _state["item_popularity"],
    )

    cold_start_service.init(
        cs_model  = _state["cold_start"],
        cb_model  = _state["cb_model"],
        pop_model = _state["popularity"],
    )

    if _state["cb_model"] is not None:
        similarity_service.init(_state["cb_model"])
    if _state["movies_df"] is not None:
        from app.data.movie_store import load_movies
        load_movies(Path("data/raw/movies.csv"))


def get_state() -> dict:
    return _state


def _loaded_summary() -> str:
    keys = ["cf_model", "cb_model", "hybrid_weighted", "hybrid_neural",
            "cold_start", "popularity"]
    return ", ".join(k for k in keys if _state[k] is not None) or "none"