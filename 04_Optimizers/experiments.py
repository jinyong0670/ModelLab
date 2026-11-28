"""Experiment definitions: learning-rate grid search and the bias-correction ablation.

Mirrors the protocol of Kingma & Ba (2015), Section 6:
  * every optimizer gets its own learning rate from a grid search
    ("hyper-parameters, such as learning rate and momentum, are searched over a
    dense grid and the results are reported using the best hyper-parameter setting"),
  * the bias-correction ablation (Section 6.4) sweeps the step size for several
    beta2 values with and without the correction terms.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import numpy as np

from data import DataSplits
from optimizers import SGD, Adam, AdamW, Momentum, Optimizer, RMSProp
from train import TrainConfig, TrainResult, train

OPTIMIZERS: dict[str, Callable[[float], Optimizer]] = {
    "SGD": lambda lr: SGD(lr=lr),
    "Momentum": lambda lr: Momentum(lr=lr, beta=0.9),
    "RMSProp": lambda lr: RMSProp(lr=lr, rho=0.9),  # optional exercise
    "Adam": lambda lr: Adam(lr=lr),
    "AdamW": lambda lr: AdamW(lr=lr, weight_decay=0.01),
}

LR_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
SEEDS = (42, 123, 2026)  # same seeds as project 03

ABLATION_BETA2 = (0.99, 0.999, 0.9999)
ABLATION_LRS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)

TRAIN_LOSS_TARGET = 0.05  # "how fast" metric: first epoch with full-train loss below this

Runs = tuple[TrainResult, ...]


def implemented_optimizers() -> dict[str, Callable[[float], Optimizer]]:
    """OPTIMIZERS minus any whose init() is still a TODO (e.g. optional RMSProp)."""
    probe = {"x": np.zeros((1, 1))}
    ready: dict[str, Callable[[float], Optimizer]] = {}
    for name, factory in OPTIMIZERS.items():
        try:
            factory(1e-3).init(probe)
        except NotImplementedError:
            print(f"  (skipping {name}: not implemented yet)")
            continue
        ready[name] = factory
    return ready


def run_seeds(make_opt: Callable[[], Optimizer], data: DataSplits,
              config: TrainConfig, seeds: Iterable[int]) -> Runs:
    return tuple(train(make_opt(), data, replace(config, seed=s)) for s in seeds)


def run_lr_grid(data: DataSplits, config: TrainConfig, seeds: Iterable[int],
                lrs: Iterable[float] = LR_GRID) -> dict[tuple[str, float], Runs]:
    seeds, lrs = tuple(seeds), tuple(lrs)
    grid: dict[tuple[str, float], Runs] = {}
    for name, factory in implemented_optimizers().items():
        for lr in lrs:
            grid[(name, lr)] = run_seeds(lambda: factory(lr), data, config, seeds)
            print(f"  {name:<9} lr={lr:<7g} mean best val loss = {mean_best_val_loss(grid[(name, lr)]):.4f}")
    return grid


def mean_best_val_loss(runs: Runs) -> float:
    """inf if any seed diverged, so an unstable learning rate can never be selected."""
    if any(r.diverged or r.best_epoch < 0 for r in runs):
        return float("inf")
    return float(np.mean([r.best_val_loss for r in runs]))


def select_best_lr(grid: dict[tuple[str, float], Runs]) -> dict[str, float]:
    best: dict[str, float] = {}
    for name in dict.fromkeys(n for n, _ in grid):
        candidates = {lr: mean_best_val_loss(runs) for (n, lr), runs in grid.items() if n == name}
        best[name] = min(candidates, key=candidates.get)
    return best


@dataclass(frozen=True)
class Summary:
    optimizer: str
    lr: float
    val_loss: tuple[float, float]  # (mean, std) over seeds
    val_acc: tuple[float, float]
    test_acc: tuple[float, float]
    epochs_to_target: tuple[float, float]  # nan if a seed never reached it


def _mean_std(values: list[float]) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values))


def epochs_to_target(result: TrainResult, target: float = TRAIN_LOSS_TARGET) -> float:
    hits = [i + 1 for i, loss in enumerate(result.train_losses) if loss < target]
    return float(hits[0]) if hits else float("nan")


def summarize(name: str, runs: Runs) -> Summary:
    return Summary(
        optimizer=name,
        lr=runs[0].lr,
        val_loss=_mean_std([r.best_val_loss for r in runs]),
        val_acc=_mean_std([r.val_accuracy for r in runs]),
        test_acc=_mean_std([r.test_accuracy for r in runs]),
        epochs_to_target=_mean_std([epochs_to_target(r) for r in runs]),
    )


AblationKey = tuple[float, bool, float]  # (beta2, bias_correction, lr)


def run_bias_correction_ablation(
    data: DataSplits, config: TrainConfig, seeds: Iterable[int],
    beta2s: Iterable[float] = ABLATION_BETA2, lrs: Iterable[float] = ABLATION_LRS,
) -> dict[AblationKey, Runs]:
    seeds, beta2s, lrs = tuple(seeds), tuple(beta2s), tuple(lrs)
    results: dict[AblationKey, Runs] = {}
    for beta2 in beta2s:
        for corrected in (True, False):
            for lr in lrs:
                def make() -> Optimizer:
                    return Adam(lr=lr, beta2=beta2, bias_correction=corrected)
                results[(beta2, corrected, lr)] = run_seeds(make, data, config, seeds)
            print(f"  beta2={beta2} bias_correction={corrected} done")
    return results


def train_loss_at_epoch(runs: Runs, epoch: int) -> float:
    """Mean full-train loss after `epoch` epochs (1-based); nan if any seed diverged first."""
    if any(len(r.train_losses) < epoch for r in runs):
        return float("nan")
    return float(np.mean([r.train_losses[epoch - 1] for r in runs]))
