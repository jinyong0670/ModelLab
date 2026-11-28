"""Multi-layer perceptron with any number of ReLU hidden layers.

Same maths as 03_Multi_Layer_Perceptron/model.py, generalised from two fixed
layers to a list of layer sizes, and with parameters kept in a dict so that
every optimizer in optimizers.py can update them in one place.

Parameter names: W1, b1, W2, b2, ..., WL, bL  (layer L is the softmax output).
"""

from __future__ import annotations

import numpy as np

Params = dict[str, np.ndarray]
# One (layer input A_prev, pre-activation Z) pair per layer, used by backward().
Cache = list[tuple[np.ndarray, np.ndarray]]

PROB_CLIP = 1e-8


def init_params(layer_sizes: tuple[int, ...], rng: np.random.Generator) -> Params:
    """He init for ReLU layers, variance 1/fan_in for the softmax layer, zero biases."""
    if len(layer_sizes) < 2:
        raise ValueError(f"Need at least input and output sizes, got {layer_sizes}")

    n_layers = len(layer_sizes) - 1
    params: Params = {}
    for i in range(1, n_layers + 1):
        fan_in, fan_out = layer_sizes[i - 1], layer_sizes[i]
        gain = 1.0 if i == n_layers else 2.0
        params[f"W{i}"] = rng.standard_normal((fan_in, fan_out)) * np.sqrt(gain / fan_in)
        params[f"b{i}"] = np.zeros((1, fan_out))
    return params


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def relu_derivative(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(float)


def softmax(z: np.ndarray) -> np.ndarray:
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def _num_layers(params: Params) -> int:
    return len(params) // 2


def forward(X: np.ndarray, params: Params) -> tuple[np.ndarray, Cache]:
    n_layers = _num_layers(params)
    cache: Cache = []
    A = X
    for i in range(1, n_layers + 1):
        Z = A @ params[f"W{i}"] + params[f"b{i}"]
        cache.append((A, Z))
        A = softmax(Z) if i == n_layers else relu(Z)
    return A, cache


def cross_entropy(y_onehot: np.ndarray, probs: np.ndarray) -> float:
    clipped = np.clip(probs, PROB_CLIP, 1 - PROB_CLIP)
    return float(-np.mean(np.sum(y_onehot * np.log(clipped), axis=1)))


def backward(y_onehot: np.ndarray, probs: np.ndarray, cache: Cache, params: Params) -> Params:
    """Gradients of the mean cross-entropy w.r.t. every parameter.

    Same maths as backward() in 03_Multi_Layer_Perceptron/model.py, repeated
    once per layer from the output layer down to layer 1.

    Inputs:
        cache[i - 1] == (A_prev, Z) for layer i (1-based), as built by forward():
            A_prev  input to layer i   (X for layer 1)
            Z       A_prev @ W_i + b_i (before ReLU / softmax)
    Returns:
        {"W1": dW1, "b1": db1, ..., "WL": dWL, "bL": dbL}, same shapes as params.
    """
    m = y_onehot.shape[0]
    grads: Params = {}

    # Output layer: softmax + cross-entropy combine to (pred - y), as in 03.
    # Dividing by m once here means no later line needs "/ m" (hence np.sum for db).
    dZ = (probs - y_onehot) / m

    for i in range(len(cache), 0, -1):  # L, L-1, ..., 1
        A_prev, _ = cache[i - 1]
        grads[f"W{i}"] = A_prev.T @ dZ                      # 03: dW2 = A1.T @ dZ2 / m
        grads[f"b{i}"] = np.sum(dZ, axis=0, keepdims=True)  # 03: db2 = mean(dZ2)

        if i > 1:  # pass dZ down to layer i-1 (layer 1 has nothing below it)
            _, Z_below = cache[i - 2]
            dA_below = dZ @ params[f"W{i}"].T                # 03: dA1 = dZ2 @ W2.T
            dZ = dA_below * relu_derivative(Z_below)         # 03: dZ1 = dA1 * relu'(Z1)

    return grads


def predict(X: np.ndarray, params: Params) -> np.ndarray:
    probs, _ = forward(X, params)
    return np.argmax(probs, axis=1)


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    encoded = np.zeros((len(y), num_classes))
    encoded[np.arange(len(y)), y] = 1.0
    return encoded
