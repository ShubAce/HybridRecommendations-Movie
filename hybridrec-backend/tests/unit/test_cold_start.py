"""
tests/unit/test_cold_start.py
------------------------------
Unit tests for app/models/cold_start.py
No MovieLens data needed.

Run:
    pytest tests/unit/test_cold_start.py -v
"""

import numpy as np
import pytest
import torch

from app.models.cold_start import (
    ANSWER_CHOICES,
    INPUT_DIM,
    OUTPUT_DIM,
    QUIZ_QUESTIONS,
    ColdStartMLP,
    ColdStartModel,
    simulate_quiz_answers,
)


# ── Quiz questions ────────────────────────────────────────────────────────────

class TestQuizQuestions:
    def test_five_questions(self):
        assert len(QUIZ_QUESTIONS) == 5

    def test_required_keys(self):
        for q in QUIZ_QUESTIONS:
            assert "id"        in q
            assert "movie_a"   in q
            assert "movie_b"   in q
            assert "dimension" in q

    def test_movie_keys(self):
        for q in QUIZ_QUESTIONS:
            for key in ["movie_a", "movie_b"]:
                assert "movieId" in q[key]
                assert "title"   in q[key]
                assert "genres"  in q[key]

    def test_unique_ids(self):
        ids = [q["id"] for q in QUIZ_QUESTIONS]
        assert len(ids) == len(set(ids))

    def test_no_duplicate_movies(self):
        all_ids = []
        for q in QUIZ_QUESTIONS:
            all_ids.append(q["movie_a"]["movieId"])
            all_ids.append(q["movie_b"]["movieId"])
        assert len(all_ids) == len(set(all_ids)), "Same movie appears in multiple questions"


# ── ColdStartMLP ──────────────────────────────────────────────────────────────

class TestColdStartMLP:
    def test_output_shape(self):
        mlp = ColdStartMLP(input_dim=5, output_dim=128)
        x   = torch.randn(8, 5)
        out = mlp(x)
        assert out.shape == (8, 128)

    def test_single_sample(self):
        mlp = ColdStartMLP()
        x   = torch.tensor([[0.0, 1.0, 0.5, 0.0, 1.0]])
        out = mlp(x)
        assert out.shape == (1, OUTPUT_DIM)

    def test_grad_flows(self):
        mlp  = ColdStartMLP()
        x    = torch.randn(4, INPUT_DIM)
        loss = mlp(x).sum()
        loss.backward()
        for p in mlp.parameters():
            assert p.grad is not None

    def test_different_inputs_different_outputs(self):
        mlp = ColdStartMLP()
        mlp.eval()
        x1 = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0]])
        x2 = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0]])
        with torch.no_grad():
            o1 = mlp(x1)
            o2 = mlp(x2)
        assert not torch.allclose(o1, o2), "Different inputs should give different outputs"

    def test_neutral_answers_produce_valid_vector(self):
        mlp = ColdStartMLP()
        mlp.eval()
        x   = torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.5]])
        with torch.no_grad():
            out = mlp(x)
        assert out.shape == (1, OUTPUT_DIM)
        assert not torch.isnan(out).any()


# ── simulate_quiz_answers ─────────────────────────────────────────────────────

class TestSimulateQuizAnswers:
    def _make_item2idx(self):
        """Map quiz movie IDs to fake internal indices."""
        item2idx = {}
        for i, q in enumerate(QUIZ_QUESTIONS):
            item2idx[q["movie_a"]["movieId"]] = i * 2
            item2idx[q["movie_b"]["movieId"]] = i * 2 + 1
        return item2idx

    def test_returns_array_of_5(self):
        item2idx     = self._make_item2idx()
        user_ratings = {0: 4.5}   # rated movie A of Q1 highly
        answers      = simulate_quiz_answers(user_ratings, item2idx)
        assert answers is not None
        assert answers.shape == (5,)

    def test_prefers_a_when_a_high_b_low(self):
        item2idx = self._make_item2idx()
        # Q1: movie_a idx=0 rated 5.0, movie_b idx=1 rated 1.0
        user_ratings = {0: 5.0, 1: 1.0}
        answers = simulate_quiz_answers(user_ratings, item2idx)
        assert answers is not None
        assert answers[0] == 0.0   # prefers A

    def test_prefers_b_when_b_high_a_low(self):
        item2idx = self._make_item2idx()
        user_ratings = {0: 1.0, 1: 5.0}
        answers = simulate_quiz_answers(user_ratings, item2idx)
        assert answers is not None
        assert answers[0] == 1.0   # prefers B

    def test_neutral_when_both_high(self):
        item2idx = self._make_item2idx()
        user_ratings = {0: 5.0, 1: 5.0}
        answers = simulate_quiz_answers(user_ratings, item2idx)
        assert answers is not None
        assert answers[0] == 0.5

    def test_neutral_when_no_ratings(self):
        item2idx     = self._make_item2idx()
        user_ratings = {}   # user has rated nothing
        answers      = simulate_quiz_answers(user_ratings, item2idx)
        # Returns None when no quiz movies rated
        assert answers is None

    def test_values_in_valid_set(self):
        item2idx = self._make_item2idx()
        # Rate all A movies highly
        user_ratings = {i * 2: 4.5 for i in range(5)}
        answers = simulate_quiz_answers(user_ratings, item2idx)
        assert answers is not None
        assert set(answers.tolist()).issubset({0.0, 0.5, 1.0})


# ── ColdStartModel ────────────────────────────────────────────────────────────

class TestColdStartModel:

    @pytest.fixture
    def cs_model(self):
        mlp   = ColdStartMLP(input_dim=5, output_dim=128)
        model = ColdStartModel()
        model.load_mlp(mlp)
        return model

    def test_get_quiz_questions(self, cs_model):
        qs = cs_model.get_quiz_questions()
        assert len(qs) == 5

    def test_answers_to_vector_shape(self, cs_model):
        answers = [0.0, 1.0, 0.5, 0.0, 1.0]
        vec     = cs_model.answers_to_vector(answers)
        assert vec.shape == (128,)

    def test_answers_to_vector_no_nan(self, cs_model):
        answers = [0.5, 0.5, 0.5, 0.5, 0.5]
        vec     = cs_model.answers_to_vector(answers)
        assert not np.isnan(vec).any()

    def test_wrong_answer_length_raises(self, cs_model):
        with pytest.raises(ValueError):
            cs_model.answers_to_vector([0.0, 1.0])   # only 2 answers

    def test_different_answers_different_vectors(self, cs_model):
        v1 = cs_model.answers_to_vector([0.0, 0.0, 0.0, 0.0, 0.0])
        v2 = cs_model.answers_to_vector([1.0, 1.0, 1.0, 1.0, 1.0])
        assert not np.allclose(v1, v2)

    def test_not_fitted_raises(self):
        model = ColdStartModel()   # not fitted
        with pytest.raises(RuntimeError):
            model.answers_to_vector([0.5] * 5)

    def test_save_load_parity(self, cs_model, tmp_path):
        path   = tmp_path / "cs_test.pt"
        cs_model.save(path)
        loaded = ColdStartModel.load(path)

        answers = [0.0, 1.0, 0.5, 0.0, 1.0]
        v_orig   = cs_model.answers_to_vector(answers)
        v_loaded = loaded.answers_to_vector(answers)
        assert np.allclose(v_orig, v_loaded, atol=1e-5)

    def test_save_load_preserves_dims(self, tmp_path):
        mlp   = ColdStartMLP(input_dim=5, output_dim=64)
        model = ColdStartModel()
        model.load_mlp(mlp)
        path   = tmp_path / "cs_64.pt"
        model.save(path)
        loaded = ColdStartModel.load(path)
        assert loaded._mlp.output_dim == 64
        assert loaded._mlp.input_dim  == 5