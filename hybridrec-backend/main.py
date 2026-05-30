"""
main.py
-------
FastAPI application entrypoint.

Run locally:
    uvicorn main:app --reload --port 8000

Production:
    uvicorn main:app --host 0.0.0.0 --port 8000 --workers 2
"""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.logging import setup_logging

setup_logging()
logger = logging.getLogger("hybridrec")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, clean up on shutdown."""
    from app.core.startup import load_models
    await load_models()
    logger.info("HybridRec API ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="HybridRec API",
    description="Hybrid Recommender System with Cold Start — MovieLens 25M",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ────────────────────────────────────────────────────────────────────
from app.api.v1.router import router as v1_router
app.include_router(v1_router, prefix="/api/v1")


@app.get("/", tags=["root"])
async def root():
    return {
        "name":    "HybridRec API",
        "version": "1.0.0",
        "docs":    "/docs",
        "health":  "/api/v1/health",
    }