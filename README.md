# ai-hw-summer-2026-nn

MNIST handwritten digit recognition with three architectures: a shallow MLP, a
CNN, and a Transformer encoder. Coursework for MSCS2201 Advanced AI and ML,
Sofia University, Summer 2026.

All models train on the 60,000 image MNIST **training** split and are evaluated
on the 10,000 image **test** split. The test split is never seen during training.

## Results

| Model | Parameters | Test accuracy | Errors / 10,000 |
| --- | ---: | ---: | ---: |
| Shallow MLP | 203,530 | 98.00% | 200 |
| CNN | 1,625,866 | **99.40%** | 60 |
| Transformer encoder | 205,066 | 97.79% | 221 |

The CNN wins. Convolution assumes nearby pixels are related and that a stroke is
the same stroke wherever it appears, and both assumptions are true of digits. The
Transformer assumes nothing and has to learn that from 60,000 images, which is
not enough. Attention wins at scale, not here.

Augmentation reverses the ordering of the gains, for the same reason: the
Transformer gains +0.98 points from it, the MLP +0.29, and the CNN nothing
(−0.03), because augmentation is telling the CNN something it was built knowing.

Per-digit breakdown and the full augmentation table:
[`results/RESULTS.md`](results/RESULTS.md). Raw numbers per run are in
`results/*.json`.

Slides summarizing all of this: [`presentation/slides.pdf`](presentation/slides.pdf).

## The three models

**Shallow MLP** (`models.py:MLP`). The image is flattened to 784 numbers and run
through one hidden layer. Flattening discards the fact that pixels have
neighbours, so the model has to learn every spatial relationship from scratch.
It is the baseline the other two are measured against.

**CNN** (`models.py:CNN`). Two convolution layers, max pooling, then a
classifier. Convolution builds in two assumptions that happen to be true of
handwritten digits: nearby pixels are related, and a stroke is the same stroke
wherever it appears in the frame. Not having to learn those from data is why it
wins here.

**Transformer encoder** (`models.py:TransformerEncoder`). The image is cut into
4x4 patches, each patch is projected to an embedding, and self-attention runs
over the sequence of 49 patches with a learned class token collecting the
result. Every patch can attend to every other patch from the first layer, so
there is no locality bias at all. Position embeddings are the only spatial
information it gets.

## Augmentation

Optional, off by default, enabled with `--augment`. Small random rotations
(±10°), translations (±10%) and scalings (0.9–1.1x) are applied to training
images only. Digits are never flipped, since a mirrored 2 is not a 2 and a
flipped 6 is a 9.

Evaluation always uses unmodified test images.

## Layout

```
data.py         MNIST loading, transforms, train/test split handling
models.py       the three architectures
train.py        training loop, saves a checkpoint
test.py         evaluation on the test split, writes results/<model>.json
summarize.py    collects results into results/RESULTS.md
run_all.sh      trains and evaluates everything from scratch
results/        committed test results
```

## Running it

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python torch torchvision

# one model
.venv/bin/python train.py --model cnn --epochs 12
.venv/bin/python test.py  --model cnn

# with augmentation
.venv/bin/python train.py --model cnn --epochs 12 --augment
.venv/bin/python test.py  --model cnn --augment

# everything, reproduces results/
./run_all.sh
```

MNIST downloads automatically on first run. Training uses Apple MPS or CUDA when
available and falls back to CPU.
