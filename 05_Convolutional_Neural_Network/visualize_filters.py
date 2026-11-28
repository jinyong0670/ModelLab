"""Step 5: apply hand-made edge filters to an MNIST digit with the NumPy conv2d.

Run from the ModelLab root (modellab environment):
    python 05_Convolutional_Neural_Network/visualize_filters.py

Saves figures/edge_filters.png next to this file.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from CNN import conv2d, maxpool
from data import data

HERE = Path(__file__).parent
FIGURE_PATH = HERE / "figures" / "edge_filters.png"
IMAGE_INDEX = 0  # test image 0 is a "7"

# Bright on the left, dark on the right -> large response at vertical edges.
VERTICAL_EDGE = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1],
], dtype=float)
HORIZONTAL_EDGE = VERTICAL_EDGE.T


def load_test_image(index: int) -> tuple[np.ndarray, int]:
    _, _, test_loader = data(batch_size=1)
    image, label = test_loader.dataset[index]
    return image.numpy(), label  # image shape (1, 32, 32)


def apply_edge_filters(image: np.ndarray) -> np.ndarray:
    # w: (C_out=2, C_in=1, 3, 3), one output channel per filter
    w = np.stack([VERTICAL_EDGE, HORIZONTAL_EDGE])[:, None]
    b = np.zeros(2)
    return conv2d(image, w, b, kernel_size=3, stride=1, padding=1)  # (2, 32, 32)


def show_signed(ax, values: np.ndarray, title: str) -> None:
    """Red = positive, blue = negative, white = 0."""
    limit = np.abs(values).max()
    ax.imshow(values, cmap="bwr", vmin=-limit, vmax=limit)
    ax.set_title(title, fontsize=10)


def main() -> None:
    image, label = load_test_image(IMAGE_INDEX)
    edges = apply_edge_filters(image)
    pooled = maxpool(edges)  # (2, 16, 16)

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
    axes[0].imshow(image[0], cmap="gray")
    axes[0].set_title(f"Input digit {label}\n(1, 32, 32)", fontsize=10)
    show_signed(axes[1], edges[0], "Vertical-edge filter\n(32, 32)")
    show_signed(axes[2], edges[1], "Horizontal-edge filter\n(32, 32)")
    show_signed(axes[3], pooled[0], "Vertical + maxpool\n(16, 16)")
    show_signed(axes[4], pooled[1], "Horizontal + maxpool\n(16, 16)")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("NumPy conv2d with hand-made filters (red = +, blue = -)")
    fig.tight_layout(rect=(0, 0, 1, 0.9))  # leave room for the suptitle

    FIGURE_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150)
    print(f"Saved {FIGURE_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
