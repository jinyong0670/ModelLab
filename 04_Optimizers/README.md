# 04. Optimizers from Scratch: Reproducing Adam (Kingma & Ba, 2015)

> **Status: exercise.** This README is the assignment sheet.
> When you are done, replace it with your own write-up in the style of 03
> (overview, equations, results, takeaways).

## 1. Goal

Implement SGD, Momentum, Adam and AdamW in NumPy (RMSProp is optional), then
check two claims from the Adam paper on a small MLP. Time budget: **1–2 days**.
After that, move on to 05 (CNN).

1. **Section 6.2 / Figure 2:** on a multi-layer network, Adam converges at
   least as fast as the other methods, each tuned to its best learning rate.
2. **Section 6.4 / Figure 4:** without bias correction, Adam becomes unstable
   when `beta2` is close to 1, especially at larger step sizes.

Paper: Diederik P. Kingma, Jimmy Ba, *Adam: A Method for Stochastic
Optimization*, ICLR 2015 ([arXiv:1412.6980](https://arxiv.org/abs/1412.6980)).
Read Section 2 (Algorithm 1), Section 3 (bias correction) and Section 6.

AdamW: Ilya Loshchilov, Frank Hutter, *Decoupled Weight Decay Regularization*,
ICLR 2019 ([arXiv:1711.05101](https://arxiv.org/abs/1711.05101)). Read Algorithm 2.

## 2. What is given and what you write

| File | Status | What it does |
|---|---|---|
| `optimizers.py` | **TODO**: `init()` and `step()` | SGD, Momentum, Adam, AdamW (+ optional RMSProp) |
| `model.py` | **TODO**: `backward()` only | N-layer MLP (generalises 03) |
| `train.py` | **TODO**: `_run_epoch()` only | Mini-batch training loop |
| `data.py` | given | Digits, same split as 03 (1149 / 288 / 360) |
| `experiments.py`, `plots.py`, `compare.py` | given | Grid search, ablation, figures |
| `tests/` | given | The grader. Don't edit tests to make them pass. |

## 3. Interface rules

```python
state = opt.init(params)                      # -> OptimizerState(step=0, slots={...})
params, state = opt.step(params, grads, state)
```

- `params` and `grads` are dicts with the same keys, e.g. `{"W1": ..., "b1": ...}`.
- **`step` must not modify its inputs**, not even in place with `-=`.
  Return new dicts and arrays. `test_step_does_not_mutate_inputs` checks this.
- Buffers go in `state.slots`, one Params-shaped dict per buffer:
  `{"v": {...}}` for Momentum, `{"m": {...}, "v": {...}}` for Adam.
- `state.step` counts how many updates have been applied.

## 4. Suggested order

Run every command from the `ModelLab` root.

| # | Task | Check |
|---|---|---|
| 1 | `SGD` (warm-up: learn the interface) | `python -m pytest 04_Optimizers/tests/test_optimizers.py -k sgd` |
| 2 | `Momentum` | `... -k momentum` |
| 3 | *(optional)* `RMSProp`: its tests are skipped until you implement it | `... -k rmsprop` |
| 4 | `Adam`, both `bias_correction=True/False` | `... -k "adam and not adamw"` |
| 5 | `AdamW` | `... -k adamw` |
| 6 | All optimizer tests | `python -m pytest 04_Optimizers/tests/test_optimizers.py` |
| 7 | `model.backward()` for any number of layers | `python -m pytest 04_Optimizers/tests/test_model.py` |
| 8 | `train._run_epoch()` | `python -m pytest 04_Optimizers/tests/test_train.py` |
| 9 | Everything | `python -m pytest 04_Optimizers` |
| 10 | Experiments: quick run (a few seconds) | `python 04_Optimizers/compare.py --quick` |
| 11 | *(optional)* full run, about 10 minutes | `python 04_Optimizers/compare.py` |

`compare.py` skips any optimizer that is still a TODO, so unfinished optional parts won't crash it.
Results go to `04_Optimizers/results/` (`results_quick/` for `--quick`):
`results.md` plus three figures.

## 5. Experiment setup (already in `compare.py`)

| | Paper (Section 6.2) | This project |
|---|---|---|
| Data | MNIST, 784-dim | Digits, 64-dim |
| Model | 2 hidden layers × 1000 ReLU | 2 hidden layers × 128 ReLU |
| Batch size | 128 | 32 |
| Regularisation | dropout (Fig. 2a) / none (Fig. 2b) | none (matches Fig. 2b) |
| LR selection | dense grid, best setting reported | grid `1e-4 … 1.0`, best mean val loss over 3 seeds |
| Adam defaults | lr=0.001, b1=0.9, b2=0.999, eps=1e-8 | same |

## 6. Questions to answer in your write-up

Required:

1. With bias correction on, the first Adam update is about `lr · sign(g)`. Show why.
2. Without bias correction, how many times larger or smaller is the first
   update? Derive it as a function of `b1` and `b2`, then compute it for
   `beta2 = 0.99, 0.999, 0.9999`. Does `bias_correction.png` match your numbers?
3. In your own words, what is the difference between AdamW and "Adam + L2"?
   (`test_adamw_differs_from_adam_with_l2_penalty` is a hint.)

Optional (after the full run):

4. Which optimizer reached a low training loss in the fewest epochs? Does that
   agree with Figure 2 of the Adam paper?
5. `lr_sensitivity.png`: which optimizers stay good across a wide range of
   learning rates?
6. Adam and AdamW give almost the same numbers here. Why? Look at
   `lr × weight_decay` and the number of updates.

## 7. Rules for yourself

- If a test fails, fix your code first. Change a test only if you can explain
  why the test is wrong.
- If you get stuck, ask for a hint and say what you tried. Hints come in
  steps: concept → formula → one line of code.
- Commit after each optimizer passes, e.g. `feat: implement Momentum optimizer`.
