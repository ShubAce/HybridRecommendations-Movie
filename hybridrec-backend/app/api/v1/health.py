"""app/api/v1/health.py — GET /health, GET /metrics"""

import os
from fastapi import APIRouter
from app.core.startup import get_state
from app.services import recommender_service

router = APIRouter()


@router.get("/health")
def health_check():
    state  = get_state()
    loaded = [k for k in ["cf_model","cb_model","hybrid_weighted",
                           "hybrid_neural","cold_start","popularity"]
              if state.get(k) is not None]
    id_maps = state.get("id_maps")
    return {
        "status":       "ok",
        "models_loaded": loaded,
        "n_users":      len(id_maps["user2idx"]) if id_maps else 0,
        "n_items":      len(id_maps["item2idx"]) if id_maps else 0,
        "strategies":   recommender_service.get_available_strategies(),
    }


@router.get("/metrics")
def get_metrics():
    """Returns last offline evaluation metrics from results/evaluation_results.csv."""
    try:
        import pandas as pd
        from pathlib import Path
        path = Path("results/evaluation_results.csv")
        if not path.exists():
            return {"note": "Run training/evaluate.py to populate metrics."}
        df = pd.read_csv(path, index_col="model")
        return {
            "models": {
                model: {
                    col: round(float(val), 4)
                    for col, val in row.items()
                    if not pd.isna(val)
                }
                for model, row in df.iterrows()
            }
        }
    except Exception as e:
        return {"error": str(e)}