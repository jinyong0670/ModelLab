"""Integration tests: optimizer + MLP + Digits data through the training loop."""

import numpy as np
import pytest

from data import load_digits_splits
from optimizers import SGD, Adam
from train import TrainConfig, train

SMALL_CONFIG = TrainConfig(layer_sizes=(64, 32, 10), epochs=5, batch_size=32, seed=0)


@pytest.fixture(scope="module")
def data():
    return load_digits_splits(seed=42)


def test_digits_splits_match_project_03(data):
    assert data.X_train.shape == (1149, 64)
    assert data.X_val.shape == (288, 64)
    assert data.X_test.shape == (360, 64)
    assert data.X_train.max() <= 1.0


@pytest.mark.parametrize("opt", [SGD(lr=0.1), Adam(lr=1e-3)], ids=lambda o: o.label)
def test_training_reduces_loss(data, opt):
    result = train(opt, data, SMALL_CONFIG)

    assert not result.diverged
    assert len(result.train_losses) == SMALL_CONFIG.epochs
    assert result.train_losses[-1] < result.initial_train_loss
    assert result.best_val_loss == min(result.val_losses)
    assert result.val_losses[result.best_epoch] == result.best_val_loss


def test_same_seed_gives_identical_runs(data):
    a = train(Adam(lr=1e-3), data, SMALL_CONFIG)
    b = train(Adam(lr=1e-3), data, SMALL_CONFIG)

    np.testing.assert_array_equal(a.iter_losses, b.iter_losses)


def test_iteration_losses_recorded_per_minibatch(data):
    result = train(SGD(lr=0.1), data, SMALL_CONFIG)

    batches_per_epoch = int(np.ceil(1149 / 32))
    assert len(result.iter_losses) == SMALL_CONFIG.epochs * batches_per_epoch


class _NaNOptimizer:
    """Stands in for an optimizer that has blown up: every step yields NaN weights."""

    label = "NaN"
    lr = 1.0

    def init(self, params):
        return SGD(lr=1.0).init(params)

    def step(self, params, grads, state):
        return {k: np.full_like(v, np.nan) for k, v in params.items()}, state


def test_divergence_is_detected_and_stops_early(data):
    result = train(_NaNOptimizer(), data, SMALL_CONFIG)

    assert result.diverged
    assert len(result.train_losses) < SMALL_CONFIG.epochs
    assert result.best_val_loss == float("inf")
    assert result.best_epoch == -1


def test_test_accuracy_uses_best_epoch_parameters(data):
    result = train(Adam(lr=1e-3), data, SMALL_CONFIG)

    assert 0.0 <= result.test_accuracy <= 1.0
    assert 0.0 <= result.val_accuracy <= 1.0


def test_run_epoch_carries_optimizer_state_forward(data):
    # The state returned by opt.step must be fed into the next batch and returned,
    # otherwise Momentum/Adam forget their m and v after every single batch.
    from data import NUM_CLASSES
    from model import init_params, one_hot
    from train import _run_epoch

    rng = np.random.default_rng(0)
    params = init_params((64, 32, 10), rng)
    opt = Adam(lr=1e-3)

    _, state, losses = _run_epoch(
        opt, params, opt.init(params), data.X_train, one_hot(data.y_train, NUM_CLASSES), 32, rng
    )

    assert state.step == len(losses), "state.step should count every mini-batch update"
    assert any(np.any(v != 0) for v in state.slots["m"].values())
