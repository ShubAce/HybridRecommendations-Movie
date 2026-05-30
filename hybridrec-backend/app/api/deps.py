"""app/api/deps.py"""
from fastapi import HTTPException, status
from app.core.startup import get_state

def get_app_state() -> dict:
    return get_state()

def require_model(key: str):
    def dep(state: dict = None):
        from fastapi import Depends
        s = get_state()
        if s.get(key) is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Model '{key}' not loaded.",
            )
        return s[key]
    return dep