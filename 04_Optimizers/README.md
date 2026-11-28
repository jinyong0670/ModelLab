# Optimizers from Scratch: Reproducing Adam

## 1. Overview

This project implements five first-order optimizers in NumPy, without
PyTorch or TensorFlow, and uses them to check two claims from the Adam paper.

- Diederik P. Kingma, Jimmy Ba. *Adam: A Method for Stochastic Optimization.*
  ICLR 2015. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
- Ilya Loshchilov, Frank Hutter. *Decoupled Weight Decay Regularization.*
  ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)

The claims checked:

1. **Section 6.2 / Figure 2:** on a multi-layer network, Adam trains at least as
   fast as the other methods when each is tuned to its best learning rate.
2. **Section 6.4 / Figure 4:** without bias correction, Adam becomes unstable
   when `beta2` is close to 1, especially at larger step sizes.

### Key Features

- SGD, Momentum, RMSProp, Adam and AdamW, implemented from their equations
- One shared interface: `init()` builds the optimizer state, `step()` returns
  new parameters and a new state without modifying its inputs
- An MLP generalized from project 03 to any number of hidden layers
- 48 unit and integration tests, including a check of Adam against Algorithm 1
  of the paper and numerical gradient checking of backpropagation
- A learning-rate grid search for every optimizer over 3 random seeds
- A bias-correction ablation of Adam over `beta2` and the step size

---

## 2. Dataset and Model

**Dataset:** Scikit-learn Digits, split exactly as in project 03.

| Split | Samples |
|---|---:|
| Training | 1,149 |
| Validation | 288 |
| Test | 360 |

Pixel values are scaled to [0, 1], and the splits are stratified.

**Model:** Input (64) → Hidden (128, ReLU) → Hidden (128, ReLU) → Output (10, Softmax)

Two hidden layers follow the setup of the paper's Section 6.2. He
initialization is used for the ReLU layers and $\mathcal{N}(0, 1/n_{\text{in}})$
for the output layer. Biases start at zero. The loss is categorical cross entropy.

---

## 3. Optimizers

In every rule below, $\theta$ is a parameter, $g$ its gradient, and $\eta$ the
learning rate. All operations are element-wise.

### SGD

$$
\theta \leftarrow \theta - \eta g
$$

This is the same update as `update_parameters()` in project 03. It struggles in
ravines, where the loss is steep in one direction and flat in another: a step
size small enough for the steep direction is too small for the flat one.

### Momentum

$$
v \leftarrow \beta v + g, \qquad \theta \leftarrow \theta - \eta v \qquad (\beta = 0.9)
$$

$v$ accumulates past gradients. Components that keep changing sign cancel out,
while components that keep the same sign build up speed.

### RMSProp

$$
s \leftarrow \rho s + (1-\rho) g^2, \qquad
\theta \leftarrow \theta - \eta \frac{g}{\sqrt{s} + \epsilon} \qquad (\rho = 0.9)
$$

$s$ is a moving average of the squared gradient. Dividing by $\sqrt{s}$ gives
every parameter a step of similar size, whatever the scale of its gradient.

### Adam (Algorithm 1 of the paper)

$$
m \leftarrow \beta_1 m + (1-\beta_1) g, \qquad
v \leftarrow \beta_2 v + (1-\beta_2) g^2
$$

$$
\hat{m} = \frac{m}{1-\beta_1^t}, \qquad
\hat{v} = \frac{v}{1-\beta_2^t}, \qquad
\theta \leftarrow \theta - \eta \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}
$$

Adam combines Momentum ($m$) with RMSProp ($v$). Because $m$ and $v$ start at
zero, they are biased toward zero during the first steps. Dividing by
$1-\beta^t$ removes that bias. $t$ counts updates and starts at 1.
Defaults: $\eta = 0.001$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$.

### AdamW

$$
\theta \leftarrow \theta - \eta \left( \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon} + \lambda \theta \right)
$$

AdamW is Adam with weight decay $\lambda$ applied directly to $\theta$. It is
compared with "Adam + L2" in Section 8.

---

## 4. Implementation

### A Shared Interface

```python
state = opt.init(params)                        # OptimizerState(step=0, slots={...})
params, state = opt.step(params, grads, state)  # new params, new state
```

- `params` and `grads` are dicts with the same keys: `{"W1": ..., "b1": ..., ...}`.
- The optimizer's memory lives in `state.slots`, one dict per buffer:

| Optimizer | `slots` |
|---|---|
| SGD | none |
| Momentum | `"v"` |
| RMSProp | `"s"` |
| Adam, AdamW | `"m"`, `"v"` |

- `step()` never modifies its inputs. It builds new dicts and a new
  `OptimizerState` and returns them, so the training loop must pass the returned
  state into the next step.

### Generalized MLP

`forward()` stores `(layer input, Z)` for every layer in `cache`.
`backward()` repeats project 03's two-layer chain rule once per layer, from the
output layer down to layer 1:

$$
dW_i = A_{i-1}^T \, dZ_i, \qquad
db_i = \sum dZ_i, \qquad
dZ_{i-1} = (dZ_i W_i^T) \odot \mathrm{ReLU}'(Z_{i-1})
$$

The output gradient $dZ_L = (\hat{Y} - Y)/m$ is divided by $m$ once, so the
bias gradient uses a sum rather than a mean.

### Training Loop

Every epoch shuffles the training set with a seeded generator and performs, for
each mini-batch: forward → record the loss → backward → `opt.step()`. A seed
fixes both the initial weights and the batch order, so with the same seed every
optimizer starts from the same weights and sees the same batches.

---

## 5. Testing

All 48 tests pass (`python -m pytest 04_Optimizers`).

| Test file | What it checks |
|---|---|
| `test_optimizers.py` | Each update rule against a hand-computed formula; Adam against a plain implementation of Algorithm 1 over 5 steps, with and without bias correction; AdamW against Algorithm 2 of Loshchilov & Hutter; inputs are never modified; every optimizer minimizes a quadratic; invalid hyperparameters are rejected |
| `test_model.py` | Parameter shapes, softmax outputs, and backpropagation against numerical gradients for every parameter of a 3-layer network |
| `test_train.py` | Loss decreases; the same seed gives identical runs; one loss per mini-batch; divergence is detected; the optimizer state is carried across mini-batches |

The last test was added after a real bug. The training loop stored the new state
under a different variable name, so Momentum and Adam silently lost their memory
after every mini-batch. The loss still went down, so no other test noticed.

---

## 6. Experiment Setup

| | Paper (Section 6.2) | This project |
|---|---|---|
| Data | MNIST, 784 features | Digits, 64 features |
| Model | 2 hidden layers × 1000 ReLU | 2 hidden layers × 128 ReLU |
| Batch size | 128 | 32 |
| Regularization | Dropout (Fig. 2a) / none (Fig. 2b) | None (matches Fig. 2b) |
| Learning rate | Dense grid search, best setting reported | Grid `1e-4 … 1.0`, best mean validation loss |
| Seeds | Not stated | 42, 123, 2026 (same as project 03) |
| Epochs | See Fig. 2 | 100 |
| Adam defaults | η = 0.001, β1 = 0.9, β2 = 0.999, ε = 1e-8 | Same |

**Learning-rate grid:** 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0

For each optimizer, the learning rate with the lowest mean (over 3 seeds) best
validation loss is selected. A learning rate where any seed diverges is never
selected. Test accuracy is measured with the parameters from the best
validation epoch. AdamW uses `weight_decay = 0.01`.

---

## 7. Results: Optimizer Comparison

Mean ± std over seeds 42, 123 and 2026, each optimizer at its selected learning rate.

| Optimizer | Selected lr | Best val loss | Val acc (%) | Test acc (%) | Epochs to train loss < 0.05 |
|---|---:|---:|---:|---:|---:|
| SGD | 0.3 | 0.0642 ± 0.0046 | 97.80 ± 0.16 | 97.50 ± 0.60 | 7.0 ± 0.0 |
| Momentum | 0.1 | 0.0440 ± 0.0185 | 98.61 ± 0.00 | 97.87 ± 0.57 | 6.0 ± 0.8 |
| RMSProp | 0.003 | **0.0264 ± 0.0112** | 98.84 ± 0.43 | 97.78 ± 0.82 | 5.7 ± 0.5 |
| Adam | 0.01 | 0.0272 ± 0.0104 | 98.73 ± 0.43 | **97.96 ± 0.13** | **5.0 ± 1.4** |
| AdamW | 0.01 | 0.0313 ± 0.0089 | 99.07 ± 0.33 | 97.78 ± 0.45 | **5.0 ± 0.8** |

![Training curves](results/training_curves.png)

![Learning-rate sensitivity](results/lr_sensitivity.png)

- **Speed:** Adam and AdamW reached a training loss below 0.05 in the fewest
  epochs, and SGD in the most. This agrees with Figure 2 of the paper.
- **Validation loss:** the adaptive methods (RMSProp, Adam, AdamW) reached about
  half the best validation loss of SGD.
- **Test accuracy:** every optimizer landed between 97.5% and 98.0%, and the
  gaps are within one standard deviation. On a dataset this small, test
  accuracy does not separate the optimizers.
- **Learning-rate sensitivity:** the adaptive methods stay below 0.1 validation
  loss for every rate from 1e-4 to 1e-2, while SGD needs a rate near 0.1–0.3.
  In exchange, they fail completely at 0.3 and above.
- **Stability:** at its selected rate, RMSProp's training loss spikes
  repeatedly, and AdamW has one large spike near update 2,500. Adam's curve is
  the smoothest of the three.

---

## 8. Bias Correction and Weight Decay

### Why the First Corrected Step Is About η

At $t = 1$, $m = (1-\beta_1)g$ and $v = (1-\beta_2)g^2$. Bias correction divides
these by exactly $1-\beta_1$ and $1-\beta_2$, so $\hat{m} = g$ and
$\hat{v} = g^2$:

$$
\Delta\theta = -\eta \frac{g}{\sqrt{g^2} + \epsilon} \approx -\eta \cdot \mathrm{sign}(g)
$$

The first step moves every parameter by about $\eta$, whatever the scale of its
gradient.

### How Large the Uncorrected Step Is

Without correction, the step is larger than the corrected one by

$$
\frac{1-\beta_1^t}{\sqrt{1-\beta_2^t}}
$$

At $t = 1$ this is $(1-\beta_1)/\sqrt{1-\beta_2}$. With $\beta_1 = 0.9$:

| β2 | t = 1 | t = 10 | t = 100 | t = 1000 |
|---|---:|---:|---:|---:|
| 0.99 | 1.00× | 2.11× | 1.26× | 1.00× |
| 0.999 | 3.16× | 6.53× | 3.24× | 1.26× |
| 0.9999 | 10.00× | 20.60× | 10.02× | 3.24× |

`test_adam_without_bias_correction_takes_oversized_first_step` confirms the
3.16× value for β2 = 0.999. One epoch has 36 updates, so with β2 = 0.9999 the
steps stay 3 to 20 times too large for roughly the first 28 epochs.

### Ablation Results

Training loss after 10 epochs, mean of 3 seeds (β1 = 0.9). A loss near
2.30 = ln 10 means the network only guesses at random.

| β2 | Bias correction | lr=1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.99 | yes | 1.0765 | 0.2396 | 0.0579 | 0.0247 | 0.0765 | 0.0666 |
| 0.99 | no | 0.8490 | 0.1891 | 0.0454 | 0.0138 | 0.0268 | 0.0511 |
| 0.999 | yes | 1.0149 | 0.2313 | 0.0586 | 0.0215 | 0.0315 | 0.1163 |
| 0.999 | no | 0.2468 | 0.0680 | 0.0122 | 0.0020 | 0.0197 | **1.2636** |
| 0.9999 | yes | 1.0047 | 0.2297 | 0.0583 | 0.0201 | 0.0180 | 0.0942 |
| 0.9999 | no | 0.0674 | 0.0147 | 0.0019 | 0.0133 | **1.6339** | **2.3035** |

![Bias-correction ablation](results/bias_correction.png)

- **With bias correction, every setting trains**, whatever β2 and step size.
- **Without it, training breaks at large step sizes, and it breaks sooner the
  closer β2 is to 1**: at lr ≥ 0.01 for β2 = 0.9999, at 0.03 for β2 = 0.999,
  and never for β2 = 0.99. This reproduces the claim of Figure 4.
  The failures last: after 100 epochs, the loss is still 1.42 and 2.30 for
  β2 = 0.9999 and 0.89 for β2 = 0.999.
- **At small step sizes, no correction trains faster.** Its steps are 3–20×
  larger (see the table above), so it behaves like Adam with a larger learning
  rate. The gain disappears once that larger rate becomes too large.

### AdamW vs Adam + L2

Adam + L2 adds $\lambda\theta$ to the gradient *before* the moment estimates:

$$
g' = g + \lambda\theta
$$

The decay term then passes through $m$ and $v$ and is divided by $\sqrt{\hat{v}}$.
Parameters with large gradients are barely decayed, and parameters with small
gradients are decayed strongly, so the decay strength is no longer $\lambda$.
AdamW keeps the decay out of $m$ and $v$ and shrinks every parameter by the
same factor $\eta\lambda$ per step. When the gradient is zero, AdamW multiplies
the weights by exactly $(1-\eta\lambda)$, which
`test_adamw_shrinks_weights_by_lr_times_decay_when_gradient_is_zero` checks.
`test_adamw_differs_from_adam_with_l2_penalty` confirms that the two methods
give different parameters.

---

## 9. Differences from the Paper

- **Dataset size:** Digits has 1,149 training images against MNIST's 60,000.
  Every optimizer reaches about 98% within a few epochs, so the differences the
  paper shows over 200 epochs are compressed into the first 5–10 epochs here.
- **Model size and dropout:** 128 hidden units instead of 1,000, and no dropout,
  so only Figure 2b (deterministic cost) is comparable.
- **Ablation model:** the paper's Figure 4 uses a variational autoencoder; this
  project repeats the ablation on the same MLP. The qualitative result matches.
- **No early stopping or decay:** validation loss rises slightly after about
  1,000 updates for every optimizer, so the best epoch comes early.
- **Seeds:** 3 seeds are enough to see the large effects (bias correction,
  learning-rate range) but not to rank optimizers whose test accuracies differ
  by less than one standard deviation.

---

## 10. Project Structure

```text
04_Optimizers/
├── optimizers.py     SGD, Momentum, RMSProp, Adam, AdamW
├── model.py          MLP with any number of hidden layers
├── data.py           Digits dataset and splits
├── train.py          Mini-batch training loop and results
├── experiments.py    Learning-rate grid search and bias-correction ablation
├── plots.py          Figures
├── compare.py        Runs all experiments, writes results/
├── conftest.py
├── tests/
│   ├── test_optimizers.py
│   ├── test_model.py
│   └── test_train.py
└── results/          results.md and figures from the full run
```

---

## 11. How to Run

Run all commands from the root directory of the ModelLab repository.

### Tests

```bash
python -m pytest 04_Optimizers
```

### Experiments

```bash
python 04_Optimizers/compare.py --quick   # 1 seed, 5 epochs, a few seconds
python 04_Optimizers/compare.py           # full run, about 10 minutes on a laptop CPU
```

---

## 12. Key Takeaways

Through this project, I learned:

- How SGD, Momentum, RMSProp, Adam and AdamW work, and what state each one carries between steps.
- Why Adam needs bias correction when $m$ and $v$ start at zero.
- How `_run_epoch()` connects the pieces: shuffle → mini-batch → forward → loss → backward → optimizer step.
- How forward and backward propagation extend from 2 layers to any number of layers through a cache.
- Why tests matter: a one-word bug made Adam lose its state every batch while the loss still went down.
