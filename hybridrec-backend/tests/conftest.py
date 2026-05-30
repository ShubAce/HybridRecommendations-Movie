"""
tests/conftest.py
-----------------
Shared pytest fixtures.
"""
import pytest
from fastapi.testclient import TestClient
from main import app


@pytest.fixture(scope="session")
def client():
    """Synchronous test client for FastAPI."""
    with TestClient(app) as c:
        yield c