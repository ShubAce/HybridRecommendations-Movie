"""
tests/integration/test_endpoints.py
--------------------------------------
Integration tests for all API endpoints.
Uses FastAPI TestClient — no real HTTP server needed.

Run:
    pytest tests/integration/test_endpoints.py -v
"""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from main import app
    with TestClient(app) as c:
        yield c


class TestRoot:
    def test_root_returns_200(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "name" in r.json()

    def test_root_has_docs_link(self, client):
        r = client.get("/")
        assert r.json()["docs"] == "/docs"


class TestHealth:
    def test_health_returns_200(self, client):
        r = client.get("/api/v1/health")
        assert r.status_code == 200

    def test_health_has_status(self, client):
        r = client.get("/api/v1/health")
        assert r.json()["status"] == "ok"

    def test_health_has_model_list(self, client):
        r = client.get("/api/v1/health")
        assert "models_loaded" in r.json()

    def test_metrics_endpoint(self, client):
        r = client.get("/api/v1/metrics")
        assert r.status_code == 200


class TestMovies:
    def test_list_movies(self, client):
        r = client.get("/api/v1/movies")
        assert r.status_code == 200
        body = r.json()
        assert "movies" in body
        assert isinstance(body["movies"], list)

    def test_movie_search(self, client):
        r = client.get("/api/v1/movies?search=toy")
        assert r.status_code == 200
        body = r.json()
        assert "movies" in body

    def test_movie_search_limit(self, client):
        r = client.get("/api/v1/movies?limit=5")
        assert r.status_code == 200
        assert len(r.json()["movies"]) <= 5

    def test_movie_not_found(self, client):
        r = client.get("/api/v1/movies/999999999")
        assert r.status_code == 404


class TestColdStartQuestions:
    def test_questions_endpoint(self, client):
        r = client.get("/api/v1/recommend/cold-start/questions")
        assert r.status_code == 200
        body = r.json()
        assert body["total"] == 5
        assert len(body["questions"]) == 5

    def test_question_structure(self, client):
        r = client.get("/api/v1/recommend/cold-start/questions")
        q = r.json()["questions"][0]
        assert "movie_a" in q
        assert "movie_b" in q
        assert "dimension" in q


class TestColdStart:
    def test_cold_start_valid(self, client):
        r = client.post("/api/v1/recommend/cold-start", json={
            "preferences": [0.0, 1.0, 0.5, 0.0, 1.0],
            "n": 5,
        })
        # 200 if model loaded, 503 if not
        assert r.status_code in (200, 503)

    def test_cold_start_invalid_answers(self, client):
        r = client.post("/api/v1/recommend/cold-start", json={
            "preferences": [0.3, 0.7, 0.0, 0.5, 1.0],  # 0.3 and 0.7 invalid
        })
        assert r.status_code == 422

    def test_cold_start_wrong_length(self, client):
        r = client.post("/api/v1/recommend/cold-start", json={
            "preferences": [0.0, 1.0],  # only 2 answers
        })
        assert r.status_code == 422

    def test_cold_start_response_structure(self, client):
        r = client.post("/api/v1/recommend/cold-start", json={
            "preferences": [0.5, 0.5, 0.5, 0.5, 0.5],
            "n": 5,
        })
        if r.status_code == 200:
            body = r.json()
            assert "recommendations" in body
            assert "latency_ms" in body
            assert len(body["recommendations"]) <= 5


class TestRecommend:
    def test_recommend_valid_user(self, client):
        r = client.get("/api/v1/recommend/0?n=5")
        assert r.status_code in (200, 503)

    def test_recommend_response_structure(self, client):
        r = client.get("/api/v1/recommend/0?n=5")
        if r.status_code == 200:
            body = r.json()
            assert "recommendations" in body
            assert "strategy" in body
            assert "latency_ms" in body

    def test_recommend_invalid_n(self, client):
        r = client.get("/api/v1/recommend/0?n=200")  # max is 100
        assert r.status_code == 422

    def test_recommend_invalid_strategy(self, client):
        r = client.get("/api/v1/recommend/0?strategy=invalid_model")
        assert r.status_code == 422


class TestSimilar:
    def test_similar_valid(self, client):
        r = client.get("/api/v1/similar/0?n=5")
        assert r.status_code in (200, 503)

    def test_similar_response_structure(self, client):
        r = client.get("/api/v1/similar/0?n=5")
        if r.status_code == 200:
            body = r.json()
            assert "similar" in body
            assert "latency_ms" in body

    def test_similar_invalid_n(self, client):
        r = client.get("/api/v1/similar/0?n=100")  # max is 50
        assert r.status_code == 422


class TestUsers:
    def test_user_history_not_found(self, client):
        r = client.get("/api/v1/users/999999999/history")
        assert r.status_code == 404

    def test_user_history_valid(self, client):
        r = client.get("/api/v1/users/0/history?limit=5")
        assert r.status_code in (200, 404)

    def test_user_history_response(self, client):
        r = client.get("/api/v1/users/0/history?limit=5")
        if r.status_code == 200:
            body = r.json()
            assert "history" in body
            assert "n_total" in body