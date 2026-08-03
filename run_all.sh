#!/usr/bin/env bash
# Train and evaluate every model, with and without augmentation.
# Reproduces everything in results/ from scratch.
set -euo pipefail

PY=${PY:-.venv/bin/python}

echo "=== baselines ==="
$PY train.py --model mlp         --epochs 15
$PY test.py  --model mlp

$PY train.py --model cnn         --epochs 12
$PY test.py  --model cnn

$PY train.py --model transformer --epochs 20
$PY test.py  --model transformer

echo "=== with augmentation ==="
$PY train.py --model mlp         --epochs 15 --augment
$PY test.py  --model mlp         --augment

$PY train.py --model cnn         --epochs 12 --augment
$PY test.py  --model cnn         --augment

$PY train.py --model transformer --epochs 20 --augment
$PY test.py  --model transformer --augment

echo "=== summary ==="
$PY summarize.py
