# Convolutional Neural Network: Reproducing LeNet-5

## 1. Overview

This project has two parts:

1. **NumPy:** implement the forward pass of 2D convolution and max pooling with
   loops, and check it against PyTorch.
2. **PyTorch:** build LeNet-5, train it on MNIST, and compare the test error
   with the paper.

Paper: Yann LeCun, Léon Bottou, Yoshua Bengio, Patrick Haffner. *Gradient-Based
Learning Applied to Document Recognition.* Proceedings of the IEEE, 1998.

| | Test error on MNIST |
|---|---:|
| LeNet-5 (paper) | 0.95% |
| **This project** | **1.11%** |

---

## 2. Part 1: Convolution and Max Pooling in NumPy

`CNN.py` implements both operations with explicit loops, using PyTorch's
channel-first layout.

| Function | Input | Output |
|---|---|---|
| `conv2d(X, w, b, kernel_size, stride, padding)` | `X (C_in, H, W)`, `w (C_out, C_in, k, k)`, `b (C_out,)` | `(C_out, H_out, W_out)` |
| `maxpool(X)` | `(C, H, W)` | `(C, H/2, W/2)` |

$$
H_{\text{out}} = \left\lfloor \frac{H + 2p - k}{s} \right\rfloor + 1
$$

Each output value is the sum of the element-wise product between a filter and
the patch it covers, **across all input channels**, plus the bias. The number of
output channels equals the number of filters.

### Verification Against PyTorch

Random inputs, filters and biases were compared with
`torch.nn.functional.conv2d` and `max_pool2d`:

| Setting | Output shape | Matches PyTorch |
|---|---|---|
| LeNet C1: 1→6 channels, 32×32, 5×5 | `(6, 28, 28)` | Yes |
| LeNet C3: 6→16 channels, 14×14, 5×5 | `(16, 10, 10)` | Yes |
| 3→4 channels, 9×9, 3×3, stride 2, padding 1 | `(4, 5, 5)` | Yes |
| Max pooling of `(6, 28, 28)` | `(6, 14, 14)` | Yes |

### Edge Filters on an MNIST Digit

Two hand-made 3×3 filters (vertical edge and its transpose) applied with the
NumPy `conv2d` (padding 1), then max pooling:

![Edge filters](figures/edge_filters.png)

The vertical-edge filter responds to the slanted stroke of the 7, and the
horizontal-edge filter responds to its top bar. Max pooling halves the size but
keeps the shape. A CNN learns filters like these from data instead of having
them designed by hand.

---

## 3. Part 2: LeNet-5 in PyTorch

### Dataset

MNIST, padded from 28×28 to 32×32 as in the paper (`ToTensor` + `Pad(2)`).

| Split | Images |
|---|---:|
| Training | 54,000 |
| Validation | 6,000 |
| Test | 10,000 |

The validation set is a seeded random 10% of the official 60,000 training images.

### Architecture

| Layer | Operation | Output shape |
|---|---|---|
| Input | | (1, 32, 32) |
| C1 | Conv 5×5, 6 filters + tanh | (6, 28, 28) |
| S2 | Max pool 2×2 | (6, 14, 14) |
| C3 | Conv 5×5, 16 filters + tanh | (16, 10, 10) |
| S4 | Max pool 2×2 | (16, 5, 5) |
| Flatten | | (400) |
| C5 | Linear 400→120 + tanh | (120) |
| F6 | Linear 120→84 + tanh | (84) |
| Output | Linear 84→10 | (10) |

**Total parameters: 61,706**

**Why convolution needs so few parameters:** C1 has only
6 × (1×5×5) + 6 = **156** parameters, because the same 6 filters are reused at
every position of the image (weight sharing). A fully connected layer with the
same input and output sizes (1,024 → 4,704) would need about **4.8 million**.

### Training

| Setting | Value |
|---|---|
| Loss | Cross entropy (`nn.CrossEntropyLoss`) |
| Optimizer | Adam, learning rate 0.001 |
| Batch size | 64 |
| Epochs | 20 (the paper also used 20 passes) |
| Model selection | Lowest validation loss |
| Seed | 42 |
| Device | NVIDIA GeForce RTX 3050 Laptop GPU |

---

## 4. Results

| Epoch | Train loss | Val loss | Val accuracy |
|---:|---:|---:|---:|
| 1 | 0.2461 | 0.0810 | 97.53% |
| 5 | 0.0257 | 0.0463 | 98.70% |
| 10 | 0.0092 | 0.0434 | 98.87% |
| **15 (best)** | 0.0066 | **0.0433** | **98.98%** |
| 20 | 0.0036 | 0.0560 | 98.72% |

| | Value |
|---|---:|
| Test accuracy | **98.89%** |
| Test error | **1.11%** (111 of 10,000 images) |
| Paper's test error | 0.95% (95 of 10,000 images) |

- Validation accuracy reached 97.5% after the first epoch.
- Training loss kept falling until the last epoch, but validation loss stopped
  improving after about epoch 6–10 and started to fluctuate. The model began to
  overfit, so the parameters from the best validation epoch (15) were restored
  before testing.

---

## 5. Differences from the Paper

| | Paper | This project |
|---|---|---|
| Training data | All 60,000 images | 54,000 (6,000 held out for validation) |
| Activation | Scaled tanh, $1.7159 \tanh(\tfrac{2}{3}a)$ | `tanh` |
| Pooling | Trainable subsampling (average × coefficient + bias, then sigmoid) | `MaxPool2d(2)` |
| C3 connections | Each map uses a subset of the 6 input maps | Every map uses all 6 |
| Output layer | RBF units | Linear + softmax cross entropy |
| Optimizer | Stochastic diagonal Levenberg–Marquardt with a set learning-rate schedule | Adam with a fixed learning rate |
| Seeds | — | One seed (42) |

Training on 6,000 fewer images and using a fixed learning rate, which lets the
validation loss fluctuate late in training, are the most likely reasons for the
gap of 16 test images.

---

## 6. Project Structure

```text
05_Convolutional_Neural_Network/
├── CNN.py                  Part 1: NumPy conv2d and maxpool
├── visualize_filters.py    Part 1: edge filters on an MNIST digit
├── data.py                 MNIST download, split, and DataLoaders
├── model.py                LeNet-5
├── train.py                Training, validation, and test evaluation
├── figures/
│   └── edge_filters.png
└── data/                   MNIST files (downloaded, not committed)
```

---

## 7. How to Run

Use the `modellab` conda environment (Python 3.13, PyTorch with CUDA), from the
root directory of the ModelLab repository.

```bash
conda activate modellab
python 05_Convolutional_Neural_Network/train.py              # downloads MNIST on the first run
python 05_Convolutional_Neural_Network/visualize_filters.py
```

---

## 8. Key Takeaways

- A convolution sums element-wise products over a local patch and all input
  channels; the number of filters sets the number of output channels.
- The output size formula explains every shape in LeNet-5: 32 → 28 → 14 → 10 → 5.
- Weight sharing is why a convolutional layer needs far fewer parameters than a
  fully connected one.
- Linear layers without an activation between them collapse into a single linear
  layer. Leaving out `tanh` between the fully connected layers kept the right
  output shape and parameter count, but made three layers act like one.
- In PyTorch, a layer is a class that stores its weights. Create it once in
  `__init__`, then call it with data in `forward`.
- A PyTorch training step is `zero_grad()` → `backward()` → `step()`, and
  evaluation uses `model.eval()` with `torch.no_grad()`.
- Setting a seed once, before the model and data loaders are created, makes
  weight initialization and batch order repeat exactly across runs.
