"""Figures for the optimizer comparison. Everything is saved to disk, nothing is shown."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments import (  # noqa: E402
    AblationKey,
    Runs,
    mean_best_val_loss,
    train_loss_at_epoch,
)

COLORS = {
    "SGD": "#7f7f7f",
    "Momentum": "#1f77b4",
    "RMSProp": "#ff7f0e",
    "Adam": "#d62728",
    "AdamW": "#9467bd",
}


def _stack(curves: list[tuple[float, ...]]) -> np.ndarray:
    shortest = min(len(c) for c in curves)
    return np.array([c[:shortest] for c in curves])


def plot_lr_sensitivity(grid: dict[tuple[str, float], Runs], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in dict.fromkeys(n for n, _ in grid):
        lrs = sorted(lr for (n, lr) in grid if n == name)
        losses = [mean_best_val_loss(grid[(name, lr)]) for lr in lrs]
        shown = [loss if np.isfinite(loss) else np.nan for loss in losses]
        ax.plot(lrs, shown, marker="o", label=name, color=COLORS[name])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Best validation loss (mean of seeds)")
    ax.set_title("Learning-rate sensitivity (gaps = diverged)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curves(best_runs: dict[str, Runs], batches_per_epoch: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for name, runs in best_runs.items():
        label = f"{name} (lr={runs[0].lr:g})"
        for ax, attr in zip(axes, ("train_losses", "val_losses")):
            curves = _stack([getattr(r, attr) for r in runs])
            iters = (np.arange(curves.shape[1]) + 1) * batches_per_epoch
            mean, std = curves.mean(axis=0), curves.std(axis=0)
            ax.plot(iters, mean, label=label, color=COLORS[name])
            ax.fill_between(iters, mean - std, mean + std, color=COLORS[name], alpha=0.15)
    for ax, title in zip(axes, ("Training cost", "Validation cost")):
        ax.set_yscale("log")
        ax.set_xlabel("Iterations (mini-batch updates)")
        ax.set_ylabel("Cross-entropy")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend()
    fig.suptitle("MLP 64-128-128-10 on Digits, each optimizer at its best learning rate")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bias_correction(ablation: dict[AblationKey, Runs], epochs: tuple[int, int],
                         early_lr: float, early_iters: int, path: Path) -> None:
    beta2s = sorted({k[0] for k in ablation})
    lrs = sorted({k[2] for k in ablation})
    cmap = plt.get_cmap("viridis", len(beta2s) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    for col, epoch in enumerate(epochs):
        ax = axes[col]
        for i, beta2 in enumerate(beta2s):
            for corrected, style in ((True, "-"), (False, "--")):
                ys = [train_loss_at_epoch(ablation[(beta2, corrected, lr)], epoch) for lr in lrs]
                tag = "with" if corrected else "without"
                ax.plot(lrs, ys, style, marker="o", color=cmap(i),
                        label=f"beta2={beta2}, {tag} correction")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Step size (lr)")
        ax.set_ylabel("Training loss")
        ax.set_title(f"After {epoch} epochs (beta1 = 0.9)")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=7)

    ax = axes[2]
    for i, beta2 in enumerate(beta2s):
        for corrected, style in ((True, "-"), (False, "--")):
            runs = ablation[(beta2, corrected, early_lr)]
            curve = _stack([r.iter_losses[:early_iters] for r in runs]).mean(axis=0)
            ax.plot(np.arange(1, len(curve) + 1), curve, style, color=cmap(i))
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Mini-batch loss")
    ax.set_title(f"First {early_iters} updates at lr = {early_lr:g}")
    ax.grid(True, which="both", alpha=0.3)

    fig.suptitle("Adam bias-correction ablation (solid = with, dashed = without)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
