"""
app/core/config.py
------------------
Centralised settings loaded from .env via pydantic-settings.
Access anywhere: from app.core.config import settings
"""

from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Model checkpoints ─────────────────────────────────────────────────────
    cf_checkpoint_path: Path = Path("checkpoints/cf_svd_128.pkl")
    content_checkpoint_path: Path = Path("checkpoints/content_emb_v1.pt")
    hybrid_checkpoint_path: Path = Path("checkpoints/hybrid_neural_v1.pt")
    cold_start_checkpoint_path: Path = Path("checkpoints/cold_start_mlp_v1.pt")

    # ── Data paths ────────────────────────────────────────────────────────────
    item_features_path: Path = Path("data/processed/item_features.parquet")
    id_maps_path: Path = Path("data/processed/id_maps.pkl")
    train_path: Path = Path("data/processed/train.parquet")
    val_path: Path = Path("data/processed/val.parquet")
    test_path: Path = Path("data/processed/test.parquet")

    # ── Server ────────────────────────────────────────────────────────────────
    cors_origins: List[str] = ["http://localhost:3000"]
    top_n_default: int = 10
    cache_max_users: int = 200_000
    log_level: str = "INFO"

    # ── MLflow ────────────────────────────────────────────────────────────────
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"


settings = Settings()