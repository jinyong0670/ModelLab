"""First-order optimizers implemented from scratch with NumPy.  << EXERCISE >>

Every optimizer follows the same functional interface:

    state = opt.init(params)
    params, state = opt.step(params, grads, state)

`step` must NOT modify its inputs: build new dicts / arrays and return them,
together with a new OptimizerState. `params` and `grads` are dicts of arrays
with identical keys and shapes, e.g. {"W1": ..., "b1": ..., "W2": ..., "b2": ...}.

What is given: the interface, hyperparameter validation, `label`, helpers.
What you write: every `init()` and `step()` marked TODO.

Check yourself, one optimizer at a time (run from the ModelLab root):

    python -m pytest 04_Optimizers/tests/test_optimizers.py -k sgd
    python -m pytest 04_Optimizers/tests/test_optimizers.py -k momentum
    ...

References
----------
- Momentum: Polyak (1964); written here in the "PyTorch" form v <- beta v + g.
- RMSProp:  Tieleman & Hinton, Coursera Lecture 6.5 (2012).  (optional)
- Adam:     Kingma & Ba, "Adam: A Method for Stochastic Optimization",
            ICLR 2015, Algorithm 1.
- AdamW:    Loshchilov & Hutter, "Decoupled Weight Decay Regularization",
            ICLR 2019, Algorithm 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

Params = dict[str, np.ndarray]


@dataclass(frozen=True)
class OptimizerState:
    """Step counter plus named per-parameter buffers.

    `slots` maps a buffer name to a Params-shaped dict, e.g. for Adam:
        OptimizerState(step=3, slots={"m": {"W1": ..., "b1": ...}, "v": {...}})
    """

    step: int = 0
    slots: dict[str, Params] = field(default_factory=dict)


class Optimizer(Protocol):
    lr: float

    @property
    def label(self) -> str: ...

    def init(self, params: Params) -> OptimizerState: ...

    def step(
        self, params: Params, grads: Params, state: OptimizerState
    ) -> tuple[Params, OptimizerState]: ...


# ----------------------------------------------------------------------
# Helpers (given)
# ----------------------------------------------------------------------

def _zeros_like(params: Params) -> Params:
    """A new dict with a zero array of the same shape for every parameter."""
    return {k: np.zeros_like(v) for k, v in params.items()}


def _check_grads(params: Params, grads: Params) -> None:
    if params.keys() != grads.keys():
        raise ValueError(
            f"Gradient keys {sorted(grads)} do not match parameter keys {sorted(params)}"
        )
    for k, value in params.items():
        if grads[k].shape != value.shape:
            raise ValueError(
                f"Gradient shape {grads[k].shape} for '{k}' does not match "
                f"parameter shape {value.shape}"
            )


def _require_positive(name: str, value: float) -> None:
    if not value > 0:
        raise ValueError(f"{name} must be > 0, got {value}")


def _require_decay(name: str, value: float) -> None:
    if not 0.0 <= value < 1.0:
        raise ValueError(f"{name} must be in [0, 1), got {value}")


# ----------------------------------------------------------------------
# Optimizers
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class SGD:
    """theta <- theta - lr * g

    Warm-up: SGD keeps no buffers, so its state is only the step counter.
    """

    lr: float

    def __post_init__(self) -> None:
        _require_positive("lr", self.lr)

    @property
    def label(self) -> str:
        return "SGD"

    def init(self, params: Params) -> OptimizerState:
        return OptimizerState()

    def step(
        self, params: Params, grads: Params, state: OptimizerState
    ) -> tuple[Params, OptimizerState]:
        _check_grads(params, grads)
        new_params = {k: params[k] - self.lr * grads[k] for k in params}
        new_state = OptimizerState(step = state.step + 1)
        return new_params, new_state


@dataclass(frozen=True)
class Momentum:
    """v <- beta * v + g
    theta <- theta - lr * v

    Buffer: "v" (velocity), starts at zero.
    """

    lr: float
    beta: float = 0.9

    def __post_init__(self) -> None:
        _require_positive("lr", self.lr)
        _require_decay("beta", self.beta)

    @property
    def label(self) -> str:
        return "Momentum"

    def init(self, params: Params) -> OptimizerState:
        return OptimizerState(slots={"v": _zeros_like(params)})

    def step(
        self, params: Params, grads: Params, state: OptimizerState
    ) -> tuple[Params, OptimizerState]:
        _check_grads(params, grads)
        v = state.slots["v"]
        new_v = {k: self.beta * v[k] + grads[k] for k in grads}
        new_params = {k: params[k] - self.lr * new_v[k] for k in params}
        new_state = OptimizerState(step = state.step + 1, slots = {"v": new_v})
        return new_params, new_state




@dataclass(frozen=True)
class RMSProp:
    """(OPTIONAL: a stepping stone to Adam's v. Skip it if you're short on time.)

    s <- rho * s + (1 - rho) * g^2    (exponential moving average of g^2)
    theta <- theta - lr * g / (sqrt(s) + eps)

    Buffer: "s", starts at zero.
    """

    lr: float
    rho: float = 0.9
    eps: float = 1e-8

    def __post_init__(self) -> None:
        _require_positive("lr", self.lr)
        _require_decay("rho", self.rho)
        _require_positive("eps", self.eps)

    @property
    def label(self) -> str:
        return "RMSProp"

    def init(self, params: Params) -> OptimizerState:
        return OptimizerState(slots={"s": _zeros_like(params)})

    def step(
        self, params: Params, grads: Params, state: OptimizerState
    ) -> tuple[Params, OptimizerState]:
        _check_grads(params, grads)
        s = state.slots["s"]
        new_s = {k: self.rho * s[k] + (1 - self.rho) * (grads[k] ** 2) for k in grads}
        new_params = {k: params[k] - self.lr * grads[k] / (np.sqrt(new_s[k]) + self.eps) for k in params}
        new_state = OptimizerState(step = state.step + 1, slots = {"s": new_s})
        return new_params, new_state


@dataclass(frozen=True)
class Adam:
    """Algorithm 1 of Kingma & Ba (2015).

    t <- t + 1
    m <- b1 * m + (1 - b1) * g        (1st moment estimate)
    v <- b2 * v + (1 - b2) * g^2      (2nd raw moment estimate)
    m_hat = m / (1 - b1^t)            (bias correction, Section 3)
    v_hat = v / (1 - b2^t)
    theta <- theta - lr * m_hat / (sqrt(v_hat) + eps)

    Buffers: "m" and "v", both start at zero.

    If `bias_correction` is False, skip the two hat-divisions and use m and v
    directly. That variant only exists for the ablation in Section 6.4.
    """

    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    bias_correction: bool = True

    def __post_init__(self) -> None:
        _require_positive("lr", self.lr)
        _require_decay("beta1", self.beta1)
        _require_decay("beta2", self.beta2)
        _require_positive("eps", self.eps)

    @property
    def label(self) -> str:
        return "Adam" if self.bias_correction else "Adam (no bias correction)"

    def init(self, params: Params) -> OptimizerState:
        return OptimizerState(slots={"m": _zeros_like(params), "v": _zeros_like(params)})

    def step(
        self, params: Params, grads: Params, state: OptimizerState
    ) -> tuple[Params, OptimizerState]:
        _check_grads(params, grads)
        m = state.slots["m"]
        v = state.slots["v"]
        t = state.step + 1
        new_m = {k: self.beta1 * m[k] + (1- self.beta1) * grads[k] for k in grads}
        new_v = {k: self.beta2 * v[k] + (1- self.beta2) * (grads[k] ** 2) for k in grads}
        if self.bias_correction:
            m_hat = {k: new_m[k] / (1 - (self.beta1 ** t)) for k in new_m}
            v_hat = {k: new_v[k] / (1 - (self.beta2 ** t)) for k in new_v}
        else:
            m_hat = new_m
            v_hat = new_v
        
        new_params = {k: params[k] - self.lr * m_hat[k] / (np.sqrt(v_hat[k]) + self.eps) for k in params}
        new_state = OptimizerState(step = t, slots = {"m": new_m, "v": new_v})
        return new_params, new_state


@dataclass(frozen=True)
class AdamW:
    """Adam with *decoupled* weight decay (Loshchilov & Hutter, 2019).

    m, v, m_hat, v_hat exactly as in Adam (always bias-corrected), then
    theta <- theta - lr * ( m_hat / (sqrt(v_hat) + eps)  +  weight_decay * theta )

    The decay term uses theta and skips m and v completely. That is the whole
    difference from "Adam + L2", which adds weight_decay * theta to g BEFORE
    the moment estimates. Decay is applied to every parameter here (biases
    included), which matches torch.optim.AdamW's default.

    Buffers: "m" and "v", both start at zero.
    """

    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.01

    def __post_init__(self) -> None:
        _require_positive("lr", self.lr)
        _require_decay("beta1", self.beta1)
        _require_decay("beta2", self.beta2)
        _require_positive("eps", self.eps)
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")

    @property
    def label(self) -> str:
        return "AdamW"

    def init(self, params: Params) -> OptimizerState:
        return OptimizerState(slots={"m": _zeros_like(params), "v": _zeros_like(params)})

    def step(
        self, params: Params, grads: Params, state: OptimizerState
    ) -> tuple[Params, OptimizerState]:
        _check_grads(params, grads)
        m = state.slots["m"]
        v = state.slots["v"]
        t = state.step + 1
        new_m = {k: self.beta1 * m[k] + (1- self.beta1) * grads[k] for k in grads}
        new_v = {k: self.beta2 * v[k] + (1- self.beta2) * (grads[k] ** 2) for k in grads}
        m_hat = {k: new_m[k] / (1 - (self.beta1 ** t)) for k in new_m}
        v_hat = {k: new_v[k] / (1 - (self.beta2 ** t)) for k in new_v}
        
        new_params = {k: params[k] - self.lr * (m_hat[k] / (np.sqrt(v_hat[k]) + self.eps) + self.weight_decay * params[k]) for k in params}
        new_state = OptimizerState(step = t, slots = {"m": new_m, "v": new_v})
        return new_params, new_state
