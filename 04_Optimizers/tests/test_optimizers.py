"""Unit tests for optimizers.py.

Each optimizer is checked against a hand-computed update rule, so a bug in the
vectorised code cannot hide behind "the loss still went down".
"""

import numpy as np
import pytest

from optimizers import SGD, Adam, AdamW, Momentum, RMSProp


def make_params() -> dict[str, np.ndarray]:
    return {"W": np.array([[1.0, -2.0], [0.5, 3.0]]), "b": np.array([[0.1, -0.1]])}


def make_grads() -> dict[str, np.ndarray]:
    return {"W": np.array([[0.2, -0.4], [1.0, 0.0]]), "b": np.array([[-0.3, 0.05]])}


ALL_OPTIMIZERS = [
    SGD(lr=0.1),
    Momentum(lr=0.1),
    RMSProp(lr=0.01),
    Adam(lr=0.01),
    Adam(lr=0.01, bias_correction=False),
    AdamW(lr=0.01, weight_decay=0.1),
]


def skip_if_optional_todo(opt) -> None:
    """RMSProp is optional: skip its tests until it is implemented."""
    if not isinstance(opt, RMSProp):
        return
    try:
        opt.init(make_params())
    except NotImplementedError:
        pytest.skip("RMSProp is optional and not implemented yet")


# ----------------------------------------------------------------------
# Update rules
# ----------------------------------------------------------------------

def test_sgd_step_matches_formula():
    params, grads = make_params(), make_grads()
    opt = SGD(lr=0.1)

    new_params, state = opt.step(params, grads, opt.init(params))

    for k in params:
        np.testing.assert_allclose(new_params[k], params[k] - 0.1 * grads[k])
    assert state.step == 1


def test_momentum_accumulates_velocity_over_two_steps():
    params, g = make_params(), make_grads()
    opt = Momentum(lr=0.1, beta=0.9)

    p1, s1 = opt.step(params, g, opt.init(params))
    p2, _ = opt.step(p1, g, s1)

    # v1 = g, v2 = 0.9 g + g = 1.9 g  ->  p2 = p0 - 0.1 * (1 + 1.9) g
    for k in params:
        np.testing.assert_allclose(p2[k], params[k] - 0.1 * 2.9 * g[k])


def test_rmsprop_two_steps_match_formula():
    params, g = make_params(), make_grads()
    opt = RMSProp(lr=0.01, rho=0.9, eps=1e-8)
    skip_if_optional_todo(opt)

    p1, s1 = opt.step(params, g, opt.init(params))
    p2, _ = opt.step(p1, g, s1)

    for k in params:
        s_1 = 0.1 * g[k] ** 2
        s_2 = 0.9 * s_1 + 0.1 * g[k] ** 2
        expected_p1 = params[k] - 0.01 * g[k] / (np.sqrt(s_1) + 1e-8)
        expected_p2 = expected_p1 - 0.01 * g[k] / (np.sqrt(s_2) + 1e-8)
        np.testing.assert_allclose(p2[k], expected_p2)


def reference_adam(params, grad_seq, lr, b1, b2, eps, bias_correction=True):
    """Algorithm 1 of Kingma & Ba (2015), written as plainly as possible."""
    p = {k: v.copy() for k, v in params.items()}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(x) for k, x in params.items()}
    for t, g in enumerate(grad_seq, start=1):
        for k in p:
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
            m_hat = m[k] / (1 - b1**t) if bias_correction else m[k]
            v_hat = v[k] / (1 - b2**t) if bias_correction else v[k]
            p[k] = p[k] - lr * m_hat / (np.sqrt(v_hat) + eps)
    return p


@pytest.mark.parametrize("bias_correction", [True, False])
def test_adam_matches_algorithm_1_over_several_steps(bias_correction):
    params = make_params()
    rng = np.random.default_rng(0)
    grad_seq = [{k: rng.standard_normal(v.shape) for k, v in params.items()} for _ in range(5)]
    opt = Adam(lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, bias_correction=bias_correction)

    p, state = params, opt.init(params)
    for g in grad_seq:
        p, state = opt.step(p, g, state)

    expected = reference_adam(params, grad_seq, 0.01, 0.9, 0.999, 1e-8, bias_correction)
    for k in params:
        np.testing.assert_allclose(p[k], expected[k])
    assert state.step == 5


def test_adam_first_step_is_about_lr_times_sign_of_gradient():
    # With bias correction, m_hat = g and v_hat = g^2 at t=1, so the step is ~lr * sign(g).
    params, g = make_params(), make_grads()
    opt = Adam(lr=0.01)

    new_params, _ = opt.step(params, g, opt.init(params))

    for k in params:
        expected_step = np.where(g[k] == 0, 0.0, 0.01 * np.sign(g[k]))
        np.testing.assert_allclose(params[k] - new_params[k], expected_step, atol=1e-6)


def test_adam_without_bias_correction_takes_oversized_first_step():
    # Without correction: m = 0.1 g, v = 0.001 g^2  ->  |step| = lr * 0.1 / sqrt(0.001) ~ 3.16 lr.
    params, g = make_params(), make_grads()
    opt = Adam(lr=0.01, beta1=0.9, beta2=0.999, bias_correction=False)

    new_params, _ = opt.step(params, g, opt.init(params))

    step = np.abs(params["W"][0, 0] - new_params["W"][0, 0])
    # rel=1e-5 leaves room for eps=1e-8 in the denominator (sqrt(v) is only ~6e-3 here).
    assert step == pytest.approx(0.01 * 0.1 / np.sqrt(0.001), rel=1e-5)


# ----------------------------------------------------------------------
# Behaviour shared by every optimizer
# ----------------------------------------------------------------------

@pytest.mark.parametrize("opt", ALL_OPTIMIZERS, ids=lambda o: o.label)
def test_step_does_not_mutate_inputs(opt):
    skip_if_optional_todo(opt)
    params, grads = make_params(), make_grads()
    params_before = {k: v.copy() for k, v in params.items()}
    grads_before = {k: v.copy() for k, v in grads.items()}
    state = opt.init(params)
    p1, s1 = opt.step(params, grads, state)
    slots_before = {name: {k: v.copy() for k, v in slot.items()} for name, slot in s1.slots.items()}

    opt.step(p1, grads, s1)

    for k in params:
        np.testing.assert_array_equal(params[k], params_before[k])
        np.testing.assert_array_equal(grads[k], grads_before[k])
    for name, slot in s1.slots.items():
        for k in slot:
            np.testing.assert_array_equal(slot[k], slots_before[name][k])


@pytest.mark.parametrize("opt", ALL_OPTIMIZERS, ids=lambda o: o.label)
def test_minimises_simple_quadratic(opt):
    skip_if_optional_todo(opt)
    # f(x) = 0.5 * ||x||^2, gradient = x, minimum at 0.
    params = {"x": np.array([[3.0, -2.0, 1.5]])}
    state = opt.init(params)
    start = np.linalg.norm(params["x"])

    for _ in range(500):
        params, state = opt.step(params, {"x": params["x"]}, state)

    assert np.linalg.norm(params["x"]) < 0.1 * start


def test_mismatched_gradient_keys_raise():
    params = make_params()
    opt = Adam(lr=0.01)

    with pytest.raises(ValueError, match="keys"):
        opt.step(params, {"W": params["W"]}, opt.init(params))


def test_mismatched_gradient_shape_raises():
    params = make_params()
    opt = SGD(lr=0.1)
    bad = {"W": np.zeros((3, 3)), "b": np.zeros((1, 2))}

    with pytest.raises(ValueError, match="shape"):
        opt.step(params, bad, opt.init(params))


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SGD(lr=0.0),
        lambda: SGD(lr=-1.0),
        lambda: Momentum(lr=0.1, beta=1.0),
        lambda: RMSProp(lr=0.1, rho=-0.1),
        lambda: AdamW(lr=0.1, weight_decay=-0.01),
        lambda: AdamW(lr=0.1, eps=0.0),
        lambda: Adam(lr=0.1, beta2=1.0),
    ],
)
def test_invalid_hyperparameters_raise(factory):
    with pytest.raises(ValueError):
        factory()


def test_labels_distinguish_adam_variants():
    assert Adam(lr=1e-3).label == "Adam"
    assert Adam(lr=1e-3, bias_correction=False).label == "Adam (no bias correction)"
    assert AdamW(lr=1e-3).label == "AdamW"


# ----------------------------------------------------------------------
# AdamW (decoupled weight decay)
# ----------------------------------------------------------------------

def reference_adamw(params, grad_seq, lr, b1, b2, eps, wd):
    """Algorithm 2 of Loshchilov & Hutter (2019) with schedule multiplier 1."""
    p = {k: v.copy() for k, v in params.items()}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(x) for k, x in params.items()}
    for t, g in enumerate(grad_seq, start=1):
        for k in p:
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
            m_hat = m[k] / (1 - b1**t)
            v_hat = v[k] / (1 - b2**t)
            p[k] = p[k] - lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * p[k])
    return p


def random_grad_seq(params, n_steps, seed=0):
    rng = np.random.default_rng(seed)
    return [{k: rng.standard_normal(v.shape) for k, v in params.items()} for _ in range(n_steps)]


def run(opt, params, grad_seq):
    p, state = params, opt.init(params)
    for g in grad_seq:
        p, state = opt.step(p, g, state)
    return p, state


def test_adamw_matches_algorithm_2_over_several_steps():
    params = make_params()
    grad_seq = random_grad_seq(params, 5)

    p, state = run(AdamW(lr=0.01, weight_decay=0.1), params, grad_seq)

    expected = reference_adamw(params, grad_seq, 0.01, 0.9, 0.999, 1e-8, 0.1)
    for k in params:
        np.testing.assert_allclose(p[k], expected[k])
    assert state.step == 5


def test_adamw_with_zero_weight_decay_equals_adam():
    params = make_params()
    grad_seq = random_grad_seq(params, 5)

    p_w, _ = run(AdamW(lr=0.01, weight_decay=0.0), params, grad_seq)
    p_a, _ = run(Adam(lr=0.01), params, grad_seq)

    for k in params:
        np.testing.assert_allclose(p_w[k], p_a[k])


def test_adamw_shrinks_weights_by_lr_times_decay_when_gradient_is_zero():
    # g = 0  ->  m = v = 0  ->  Adam part is 0, only the decay term acts.
    params = make_params()
    zero = {k: np.zeros_like(v) for k, v in params.items()}

    p, _ = run(AdamW(lr=0.01, weight_decay=0.1), params, [zero, zero])

    for k in params:
        np.testing.assert_allclose(p[k], params[k] * (1 - 0.01 * 0.1) ** 2)


def test_adamw_differs_from_adam_with_l2_penalty():
    # "Adam + L2" feeds g + wd * theta into Adam; AdamW keeps the decay out of m and v.
    params = make_params()
    grad_seq = random_grad_seq(params, 5)
    wd = 0.1

    p_w, _ = run(AdamW(lr=0.01, weight_decay=wd), params, grad_seq)

    adam, p_l2 = Adam(lr=0.01), params
    state = adam.init(params)
    for g in grad_seq:
        g_l2 = {k: g[k] + wd * p_l2[k] for k in g}
        p_l2, state = adam.step(p_l2, g_l2, state)

    assert not np.allclose(p_w["W"], p_l2["W"])
