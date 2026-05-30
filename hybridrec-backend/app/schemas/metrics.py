"""app/schemas/metrics.py"""
from typing import List, Optional
from pydantic import BaseModel


class ModelMetrics(BaseModel):
    model_name: str
    ndcg_at_5: Optional[float] = None
    ndcg_at_10: Optional[float] = None
    ndcg_at_20: Optional[float] = None
    precision_at_10: Optional[float] = None
    recall_at_10: Optional[float] = None
    coverage: Optional[float] = None
    intra_list_diversity: Optional[float] = None