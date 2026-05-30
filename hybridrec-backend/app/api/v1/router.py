"""app/api/v1/router.py"""

from fastapi import APIRouter
from app.api.v1 import cold_start, health, movies, recommend, similar, users

router = APIRouter()
router.include_router(health.router,     prefix="",             tags=["health"])
router.include_router(recommend.router,  prefix="/recommend",   tags=["recommendations"])
router.include_router(cold_start.router, prefix="/recommend",   tags=["cold-start"])
router.include_router(similar.router,    prefix="/similar",     tags=["similarity"])
router.include_router(movies.router,     prefix="/movies",      tags=["movies"])
router.include_router(users.router,      prefix="/users",       tags=["users"])