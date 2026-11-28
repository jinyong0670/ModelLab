"""Mini-batch training loop shared by every optimizer.

For a fair comparison, a given seed fixes both the weight initialisation and
the mini-batch order, so two optimizers with the same seed start from the same
weights and see the same batches.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data import NUM_CLASSES, DataSplits
from model import Params, backward, cross_entropy, forward, init_params, one_hot, predict
from optimizers import Optimizer


@dataclass(frozen=True)
class TrainConfig:
    layer_sizes: tuple[int, ...]
    epochs: int
    batch_size: int
    seed: int


@dataclass(frozen=True)
class TrainResult:
    optimizer: str
    lr: float
    seed: int
    initial_train_loss: float
    iter_losses: tuple[float, ...]  # loss of every mini-batch, before its update
    train_losses: tuple[float, ...]  # full training-set loss after each epoch
    val_losses: tuple[float, ...]
    best_epoch: int  # -1 if no finite validation loss was ever seen
    best_val_loss: float
    val_accuracy: float  # at best_epoch
    test_accuracy: float  # at best_epoch
    diverged: bool


def _accuracy(X: np.ndarray, y: np.ndarray, params: Params | None) -> float:
    if params is None:
        return 0.0
    return float(np.mean(predict(X, params) == y))


def _run_epoch(
    opt: Optimizer, params: Params, state, X: np.ndarray, Y: np.ndarray,
    batch_size: int, rng: np.random.Generator,
) -> tuple[Params, object, list[float]]:
    """One pass over the training set in shuffled mini-batches.  << EXERCISE >>

    For each mini-batch: forward -> record its loss -> backward -> opt.step.
    Return (params, optimizer state, list of mini-batch losses).

    Rules the tests rely on:
      * shuffle with `rng.permutation`, called exactly once per epoch, so
        the same seed gives identical runs;
      * record each batch's loss BEFORE that batch's update;
      * the last batch may be smaller than batch_size (1149 is not a multiple of 32).

    Check:
        python -m pytest 04_Optimizers/tests/test_train.py
    """
    batch_losses = []
    indices = rng.permutation(X.shape[0])
    X_shuffle = X[indices]
    Y_shuffle = Y[indices]

    for i in range(0, X.shape[0], batch_size):
        X_batch = X_shuffle[i : i + batch_size]
        Y_batch = Y_shuffle[i : i + batch_size]

        pred, cache = forward(X_batch, params)
        batch_losses.append(cross_entropy(Y_batch, pred))

        grads = backward(Y_batch, pred, cache, params)
        params, state = opt.step(params, grads, state)

    return params, state, batch_losses



def _is_finite(params: Params, *losses: float) -> bool:
    return all(np.isfinite(x) for x in losses) and all(
        np.all(np.isfinite(v)) for v in params.values()
    )


def train(opt: Optimizer, data: DataSplits, config: TrainConfig) -> TrainResult:
    rng = np.random.default_rng(config.seed)
    params = init_params(config.layer_sizes, rng)
    state = opt.init(params)
    Y_train = one_hot(data.y_train, NUM_CLASSES)
    Y_val = one_hot(data.y_val, NUM_CLASSES)
    initial_loss = cross_entropy(Y_train, forward(data.X_train, params)[0])

    iter_losses: list[float] = []
    train_losses: list[float] = []
    val_losses: list[float] = []
    best = (-1, float("inf"), None)  # (epoch, val_loss, params)
    diverged = False

    for epoch in range(config.epochs):
        params, state, batch_losses = _run_epoch(
            opt, params, state, data.X_train, Y_train, config.batch_size, rng
        )
        iter_losses.extend(batch_losses)
        train_loss = cross_entropy(Y_train, forward(data.X_train, params)[0])
        val_loss = cross_entropy(Y_val, forward(data.X_val, params)[0])
        if not _is_finite(params, train_loss, val_loss, *batch_losses):
            diverged = True
            break
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if val_loss < best[1]:
            best = (epoch, val_loss, params)

    best_epoch, best_val_loss, best_params = best
    return TrainResult(
        optimizer=opt.label,
        lr=opt.lr,
        seed=config.seed,
        initial_train_loss=initial_loss,
        iter_losses=tuple(iter_losses),
        train_losses=tuple(train_losses),
        val_losses=tuple(val_losses),
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        val_accuracy=_accuracy(data.X_val, data.y_val, best_params),
        test_accuracy=_accuracy(data.X_test, data.y_test, best_params),
        diverged=diverged,
    )
