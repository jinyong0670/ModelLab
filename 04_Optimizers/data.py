"""Scikit-learn Digits, split exactly like 03_Multi_Layer_Perceptron/validation.py."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

PIXEL_MAX = 16.0
NUM_CLASSES = 10


@dataclass(frozen=True)
class DataSplits:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def load_digits_splits(seed: int = 42) -> DataSplits:
    """64-pixel digits scaled to [0, 1]; 64% train / 16% val / 20% test, stratified."""
    digits = load_digits()
    X = digits.data / PIXEL_MAX
    y = digits.target

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.2, random_state=seed, stratify=y_trainval
    )
    return DataSplits(X_train, y_train, X_val, y_val, X_test, y_test)
