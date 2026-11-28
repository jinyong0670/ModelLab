"""Tests for the dict-based, multi-layer MLP in model.py."""

import numpy as np
import pytest

from model import backward, cross_entropy, forward, init_params, one_hot, predict


@pytest.fixture
def tiny_problem():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((7, 5))
    y = one_hot(rng.integers(0, 3, size=7), 3)
    params = init_params((5, 6, 4, 3), rng)
    return X, y, params


def test_init_params_shapes_and_zero_biases():
    params = init_params((64, 128, 128, 10), np.random.default_rng(0))

    assert set(params) == {"W1", "b1", "W2", "b2", "W3", "b3"}
    assert params["W1"].shape == (64, 128)
    assert params["W2"].shape == (128, 128)
    assert params["W3"].shape == (128, 10)
    assert params["b3"].shape == (1, 10)
    assert all(np.all(params[f"b{i}"] == 0) for i in (1, 2, 3))


def test_init_params_is_reproducible_for_same_seed():
    a = init_params((4, 3, 2), np.random.default_rng(7))
    b = init_params((4, 3, 2), np.random.default_rng(7))

    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_init_params_rejects_too_few_layers():
    with pytest.raises(ValueError):
        init_params((10,), np.random.default_rng(0))


def test_forward_returns_probabilities(tiny_problem):
    X, _, params = tiny_problem

    probs, _ = forward(X, params)

    assert probs.shape == (7, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert np.all(probs >= 0)


def test_backward_matches_numerical_gradient(tiny_problem):
    X, y, params = tiny_problem
    probs, cache = forward(X, params)
    grads = backward(y, probs, cache, params)
    eps = 1e-5

    for name, value in params.items():
        for idx in np.ndindex(value.shape):
            plus = {**params, name: value.copy()}
            minus = {**params, name: value.copy()}
            plus[name][idx] += eps
            minus[name][idx] -= eps
            numerical = (
                cross_entropy(y, forward(X, plus)[0]) - cross_entropy(y, forward(X, minus)[0])
            ) / (2 * eps)
            assert grads[name][idx] == pytest.approx(numerical, abs=1e-7), (name, idx)


def test_predict_returns_class_indices(tiny_problem):
    X, _, params = tiny_problem

    preds = predict(X, params)

    assert preds.shape == (7,)
    assert set(np.unique(preds)) <= {0, 1, 2}


def test_one_hot_encoding():
    np.testing.assert_array_equal(one_hot(np.array([2, 0]), 3), [[0, 0, 1], [1, 0, 0]])
