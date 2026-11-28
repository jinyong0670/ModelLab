"""Run every experiment, save figures, and write results/results.md.

    python compare.py           # full run, about 12 minutes on a laptop CPU
    python compare.py --quick   # 1 seed, 5 epochs, small grid: smoke test only
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from data import load_digits_splits
from experiments import (
    ABLATION_BETA2,
    ABLATION_LRS,
    LR_GRID,
    SEEDS,
    TRAIN_LOSS_TARGET,
    Summary,
    run_bias_correction_ablation,
    run_lr_grid,
    select_best_lr,
    summarize,
    train_loss_at_epoch,
)
from plots import plot_bias_correction, plot_lr_sensitivity, plot_training_curves
from train import TrainConfig

HERE = Path(__file__).parent
LAYER_SIZES = (64, 128, 128, 10)  # two hidden layers, as in the paper's Section 6.2 MLP
BATCH_SIZE = 32
EPOCHS = 100
ABLATION_EPOCHS = (10, 100)
EARLY_LR = 1e-2
EARLY_ITERS = 150


def _pm(stat: tuple[float, float], fmt: str, scale: float = 1.0) -> str:
    mean, std = stat
    if math.isnan(mean):
        return "not reached"
    return f"{mean * scale:{fmt}} ± {std * scale:{fmt}}"


def summary_table(summaries: list[Summary]) -> str:
    rows = [
        "| Optimizer | Selected lr | Best val loss | Val acc (%) | Test acc (%) "
        f"| Epochs to train loss < {TRAIN_LOSS_TARGET} |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        rows.append(
            f"| {s.optimizer} | {s.lr:g} | {_pm(s.val_loss, '.4f')} | {_pm(s.val_acc, '.2f', 100)} "
            f"| {_pm(s.test_acc, '.2f', 100)} | {_pm(s.epochs_to_target, '.1f')} |"
        )
    return "\n".join(rows)


def ablation_table(ablation, beta2s, lrs, epoch: int) -> str:
    header = "| beta2 | bias correction | " + " | ".join(f"lr={lr:g}" for lr in lrs) + " |"
    rows = [header, "|---|---|" + "---:|" * len(lrs)]
    for beta2 in beta2s:
        for corrected in (True, False):
            cells = []
            for lr in lrs:
                loss = train_loss_at_epoch(ablation[(beta2, corrected, lr)], epoch)
                cells.append("diverged" if math.isnan(loss) else f"{loss:.4f}")
            rows.append(f"| {beta2} | {'yes' if corrected else 'no'} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main(quick: bool) -> None:
    seeds = SEEDS[:1] if quick else SEEDS
    epochs = 5 if quick else EPOCHS
    lr_grid = (1e-3, 1e-1) if quick else LR_GRID
    ablation_lrs = (1e-3, 1e-2) if quick else ABLATION_LRS
    ablation_epochs = (2, 5) if quick else ABLATION_EPOCHS
    out_dir = HERE / ("results_quick" if quick else "results")
    out_dir.mkdir(exist_ok=True)

    data = load_digits_splits(seed=42)
    config = TrainConfig(layer_sizes=LAYER_SIZES, epochs=epochs, batch_size=BATCH_SIZE, seed=seeds[0])
    batches_per_epoch = math.ceil(len(data.y_train) / BATCH_SIZE)

    print("[1/2] Learning-rate grid search")
    grid = run_lr_grid(data, config, seeds, lr_grid)
    best_lr = select_best_lr(grid)
    best_runs = {name: grid[(name, lr)] for name, lr in best_lr.items()}
    summaries = [summarize(name, runs) for name, runs in best_runs.items()]
    plot_lr_sensitivity(grid, out_dir / "lr_sensitivity.png")
    plot_training_curves(best_runs, batches_per_epoch, out_dir / "training_curves.png")

    print("[2/2] Bias-correction ablation")
    ablation = run_bias_correction_ablation(data, config, seeds, ABLATION_BETA2, ablation_lrs)
    plot_bias_correction(ablation, ablation_epochs, EARLY_LR if not quick else ablation_lrs[-1],
                         EARLY_ITERS, out_dir / "bias_correction.png")

    report = "\n\n".join([
        f"# Results\n\nSeeds: {list(seeds)} · epochs: {epochs} · batch size: {BATCH_SIZE} "
        f"· layers: {LAYER_SIZES}",
        "## Optimizer comparison (each at its best lr)\n\n" + summary_table(summaries),
        *[
            f"## Bias-correction ablation: training loss after {e} epochs\n\n"
            + ablation_table(ablation, ABLATION_BETA2, ablation_lrs, e)
            for e in ablation_epochs
        ],
    ])
    (out_dir / "results.md").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="tiny smoke-test run")
    main(parser.parse_args().quick)
