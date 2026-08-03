"""Train one model on the MNIST training split.

Usage:
    python train.py --model cnn --epochs 5
    python train.py --model cnn --epochs 5 --augment

Only the training split is touched here. Evaluation lives in test.py.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

import data
from models import build, count_parameters

CHECKPOINT_DIR = Path("checkpoints")


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train(model_name: str, epochs: int, lr: float, batch_size: int, augment: bool):
    device = pick_device()
    torch.manual_seed(0)

    model = build(model_name).to(device)
    loader = data.train_loader(batch_size=batch_size, augment=augment)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"model      : {model_name}")
    print(f"parameters : {count_parameters(model):,}")
    print(f"device     : {device}")
    print(f"augment    : {augment}")
    print(f"train size : {len(loader.dataset):,} images")
    print()

    started = time.time()
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, correct, seen = 0.0, 0, 0

        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            seen += labels.size(0)

        epoch_loss = running_loss / seen
        epoch_acc = 100.0 * correct / seen
        history.append({"epoch": epoch, "loss": epoch_loss, "train_acc": epoch_acc})
        print(f"epoch {epoch}/{epochs}  loss {epoch_loss:.4f}  train acc {epoch_acc:.2f}%")

    elapsed = time.time() - started
    print(f"\ntrained in {elapsed:.1f}s")

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    suffix = "-aug" if augment else ""
    path = CHECKPOINT_DIR / f"{model_name}{suffix}.pt"
    torch.save(
        {
            "model": model_name,
            "augment": augment,
            "epochs": epochs,
            "state_dict": model.state_dict(),
            "parameters": count_parameters(model),
            "train_seconds": round(elapsed, 1),
            "history": history,
        },
        path,
    )
    print(f"saved {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="Train an MNIST classifier.")
    parser.add_argument("--model", required=True, choices=["mlp", "cnn", "transformer"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--augment",
        action="store_true",
        help="apply small rotations, shifts and scalings to the training images",
    )
    args = parser.parse_args()

    train(args.model, args.epochs, args.lr, args.batch_size, args.augment)


if __name__ == "__main__":
    main()
