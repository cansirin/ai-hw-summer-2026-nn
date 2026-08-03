"""Evaluate a trained model on the MNIST test split.

Usage:
    python test.py --model cnn
    python test.py --model cnn --augment    # evaluates the augmented checkpoint

Writes a JSON file per run into results/ and prints a per-digit breakdown. The
test split is never used for training, only here.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

import data
from models import build

CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate(model_name: str, augment: bool):
    device = pick_device()
    suffix = "-aug" if augment else ""
    ckpt_path = CHECKPOINT_DIR / f"{model_name}{suffix}.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"no checkpoint at {ckpt_path}, run train.py first")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build(model_name).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    loader = data.test_loader()
    criterion = nn.CrossEntropyLoss(reduction="sum")

    total_loss, correct, seen = 0.0, 0, 0
    per_digit_correct = [0] * 10
    per_digit_total = [0] * 10

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels).item()
            predictions = logits.argmax(1)
            correct += (predictions == labels).sum().item()
            seen += labels.size(0)

            for label, prediction in zip(labels.tolist(), predictions.tolist()):
                per_digit_total[label] += 1
                per_digit_correct[label] += int(label == prediction)

    accuracy = 100.0 * correct / seen
    per_digit = {
        str(d): round(100.0 * per_digit_correct[d] / per_digit_total[d], 2)
        for d in range(10)
    }

    print(f"model      : {model_name}{suffix}")
    print(f"test size  : {seen:,} images (test split only)")
    print(f"test loss  : {total_loss / seen:.4f}")
    print(f"test acc   : {accuracy:.2f}%  ({correct:,}/{seen:,})")
    print(f"errors     : {seen - correct:,}")
    print("\nper-digit accuracy:")
    for digit, value in per_digit.items():
        print(f"  {digit}: {value:.2f}%")

    result = {
        "model": model_name,
        "augment": augment,
        "parameters": checkpoint["parameters"],
        "epochs": checkpoint["epochs"],
        "train_seconds": checkpoint["train_seconds"],
        "test_accuracy": round(accuracy, 2),
        "test_loss": round(total_loss / seen, 4),
        "test_errors": seen - correct,
        "test_size": seen,
        "per_digit_accuracy": per_digit,
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{model_name}{suffix}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nwrote {out}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate an MNIST classifier.")
    parser.add_argument("--model", required=True, choices=["mlp", "cnn", "transformer"])
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()

    evaluate(args.model, args.augment)


if __name__ == "__main__":
    main()
