# Results

All models trained on the 60,000 image MNIST training split and evaluated
on the 10,000 image test split. The test split was never used for training.

| Model | Augmented | Parameters | Epochs | Train time | Test accuracy | Errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Shallow MLP | no | 203,530 | 15 | 36.3s | 98.00% | 200 |
| Shallow MLP | yes | 203,530 | 15 | 51.4s | 98.29% | 171 |
| CNN | no | 1,625,866 | 12 | 139.9s | 99.40% | 60 |
| CNN | yes | 1,625,866 | 12 | 128.6s | 99.37% | 63 |
| Transformer encoder | no | 205,066 | 20 | 567.1s | 97.79% | 221 |
| Transformer encoder | yes | 205,066 | 20 | 798.0s | 98.77% | 123 |

## What augmentation bought

| Model | Baseline | Augmented | Change |
| --- | ---: | ---: | ---: |
| Shallow MLP | 98.00% | 98.29% | +0.29 |
| CNN | 99.40% | 99.37% | -0.03 |
| Transformer encoder | 97.79% | 98.77% | +0.98 |

## Per-digit accuracy (baseline runs)

| Model | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shallow MLP | 98.8 | 99.2 | 98.5 | 96.7 | 98.3 | 98.0 | 98.5 | 97.4 | 97.7 | 96.8 |
| CNN | 99.8 | 99.9 | 99.6 | 99.6 | 99.7 | 98.8 | 99.7 | 99.1 | 99.2 | 98.5 |
| Transformer encoder | 98.9 | 99.0 | 97.7 | 99.6 | 97.7 | 93.5 | 97.2 | 97.8 | 98.2 | 97.7 |
