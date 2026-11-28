# Results

Seeds: [42] · epochs: 5 · batch size: 32 · layers: (64, 128, 128, 10)

## Optimizer comparison (each at its best lr)

| Optimizer | Selected lr | Best val loss | Val acc (%) | Test acc (%) | Epochs to train loss < 0.05 |
|---|---:|---:|---:|---:|---:|
| SGD | 0.1 | 0.1707 ± 0.0000 | 97.22 ± 0.00 | 93.33 ± 0.00 | not reached |
| Momentum | 0.1 | 0.1147 ± 0.0000 | 96.18 ± 0.00 | 96.11 ± 0.00 | 5.0 ± 0.0 |
| RMSProp | 0.001 | 0.1588 ± 0.0000 | 97.57 ± 0.00 | 95.28 ± 0.00 | not reached |
| Adam | 0.001 | 0.1656 ± 0.0000 | 96.53 ± 0.00 | 95.56 ± 0.00 | not reached |
| AdamW | 0.001 | 0.1656 ± 0.0000 | 96.53 ± 0.00 | 95.56 ± 0.00 | not reached |

## Bias-correction ablation: training loss after 2 epochs

| beta2 | bias correction | lr=0.001 | lr=0.01 |
|---|---|---:|---:|
| 0.99 | yes | 0.4874 | 0.1268 |
| 0.99 | no | 0.2489 | 0.1307 |
| 0.999 | yes | 0.4799 | 0.1156 |
| 0.999 | no | 0.1282 | 0.1806 |
| 0.9999 | yes | 0.4792 | 0.1115 |
| 0.9999 | no | 0.1117 | 2.3086 |

## Bias-correction ablation: training loss after 5 epochs

| beta2 | bias correction | lr=0.001 | lr=0.01 |
|---|---|---:|---:|
| 0.99 | yes | 0.1457 | 0.0336 |
| 0.99 | no | 0.1025 | 0.0184 |
| 0.999 | yes | 0.1414 | 0.1135 |
| 0.999 | no | 0.0327 | 0.0649 |
| 0.9999 | yes | 0.1408 | 0.0881 |
| 0.9999 | no | 0.0094 | 2.3050 |
