# ResNet: Reproducing ResNet-20 on CIFAR-10

## 1. Overview

This project builds ResNet-20 in PyTorch and trains it on CIFAR-10 with the
setup of the paper's CIFAR-10 experiment (Section 4.2).

Paper: Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. *Deep Residual
Learning for Image Recognition.* CVPR 2016.
[arXiv:1512.03385](https://arxiv.org/abs/1512.03385)

| | Parameters | Test error on CIFAR-10 |
|---|---:|---:|
| ResNet-20 (paper, Table 6) | 0.27M | 8.75% |
| **This project** | **269,722** | **9.02%** |

**The problem ResNet solves:** stacking more layers should help, but beyond a
certain depth, plain networks get *worse*, even on the training set (the
degradation problem). ResNet adds shortcut connections that add a block's input
to its output, so extra layers can at worst learn to pass their input through.

---

## 2. Dataset

CIFAR-10: 32×32 color images in 10 classes.

| Split | Images | Transform |
|---|---:|---|
| Training | 45,000 | Random crop (4-pixel padding) + horizontal flip + normalize |
| Validation | 5,000 | Normalize only |
| Test | 10,000 | Normalize only |

- The 45,000 / 5,000 split follows the paper. It uses a seeded permutation of
  the 50,000 training images and `Subset`, so the training and validation sets
  never share an image.
- The dataset is loaded twice with different transforms, because
  `random_split` would make the validation set share the training augmentation.
- Normalization uses the per-channel mean (0.4914, 0.4822, 0.4465) and standard
  deviation (0.2470, 0.2435, 0.2616) of the CIFAR-10 training images.

---

## 3. Model

### Basic Block

```text
x ──────────────────────────────┐ shortcut
│                               │
conv 3×3 → BN → ReLU            │
conv 3×3 → BN                   │
│                               │
└──────────────( + )◀───────────┘
                 │
               ReLU
```

When a block halves the size and doubles the channels, the shortcut uses the
paper's **option A**, which has no parameters: take every second pixel
(`x[:, :, ::2, ::2]`), then pad zero channels on both sides
(`F.pad(..., (0, 0, 0, 0, p, p))`).

### ResNet-20

| Stage | Layers | Output shape |
|---|---|---|
| Input | | (3, 32, 32) |
| First conv | Conv 3×3, 16 filters + BN + ReLU | (16, 32, 32) |
| Stage 1 | 3 basic blocks, 16 channels | (16, 32, 32) |
| Stage 2 | 3 basic blocks, 32 channels, first with stride 2 | (32, 16, 16) |
| Stage 3 | 3 basic blocks, 64 channels, first with stride 2 | (64, 8, 8) |
| Pooling | Global average pooling | (64) |
| Output | Linear 64→10 | (10) |

1 + 9 × 2 + 1 = **20 layers**, **269,722 parameters**, matching the paper's 0.27M.
Convolutions use `bias=False` because the following BatchNorm adds its own shift.

---

## 4. Training

| Setting | Value |
|---|---|
| Optimizer | SGD, momentum 0.9, weight decay 1e-4 |
| Batch size | 128 |
| Learning rate | 0.1, divided by 10 after epochs 91 and 136 |
| Epochs | 182 |
| Model selection | Lowest validation loss |
| Seed | 42 |
| Device | NVIDIA GeForce RTX 3050 Laptop GPU, about 22 s per epoch (about 67 min total) |

The paper's schedule is given in updates: divide the learning rate at 32k and
48k updates and stop at 64k. With 45,000 images and batch size 128, one epoch is
352 updates, so these become epochs **91, 136 and 182**.

---

## 5. Results

| | Accuracy | Error |
|---|---:|---:|
| Validation (best model) | 91.52% | 8.48% |
| **Test** | **90.98%** | **9.02%** (902 of 10,000 images) |
| Paper test | 91.25% | 8.75% (875 of 10,000 images) |

The reproduction is within 0.27 percentage points of the paper.

---

## 6. Differences from the Paper

| | Paper | This project |
|---|---|---|
| Weight initialization | He initialization | PyTorch default |
| Input preprocessing | Per-pixel mean subtracted | Per-channel mean and std normalization |
| Evaluated model | Model after the last update (64k) | Epoch with the lowest validation loss |
| Hardware | 2 GPUs, batch 128 | 1 GPU, batch 128 |
| Runs | One run for ResNet-20 | One seed (42) |

Results typically move by a few tenths of a percentage point between seeds, so
the 0.27-point gap is within run-to-run variation.

---

## 7. Project Structure

```text
06_ResNet/
├── data.py      CIFAR-10 download, augmentation, 45k/5k/10k split
├── model.py     BasicBlock (option A shortcut) and ResNet-20
├── train.py     SGD with momentum, learning-rate schedule, evaluation
├── data/        CIFAR-10 files (downloaded, not committed)
└── resnet_best.pt  Best weights (not committed)
```

---

## 8. How to Run

Use the `modellab` conda environment (PyTorch with CUDA), from the root of the
ModelLab repository.

```bash
conda activate modellab
python 06_ResNet/train.py
```

Check that training actually runs on the GPU: an epoch should take about
20 seconds. Running the same script with a CPU-only PyTorch makes each epoch
several times slower.

---

## 9. Key Takeaways

- A residual block adds its input to its output, so a deeper network can always
  fall back to passing the input through. This is what lets ResNet go deeper
  without the degradation problem.
- When the shape changes, the shortcut has to match it. Option A does this with
  subsampling and zero channels, without adding parameters.
- BatchNorm uses batch statistics in training and running statistics in
  evaluation, so `model.train()` and `model.eval()` matter.
- Validation data must not be augmented. With `random_split`, both splits share
  one transform, so the dataset is loaded twice and split with `Subset`.
- A learning-rate scheduler only works if `scheduler.step()` is called every
  epoch. Without it, the learning rate silently stays at 0.1.
- Matching the parameter count with the paper (269,722) is a quick check that
  the architecture is built correctly.
- Always check which Python runs the training. A CPU-only PyTorch installed
  elsewhere on the machine ran the first attempt on the CPU.
