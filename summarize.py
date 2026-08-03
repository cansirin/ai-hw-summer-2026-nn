"""Collect every results/*.json into a single markdown table.

Run after train.py and test.py have produced results. Writes results/RESULTS.md.
"""

import json
from pathlib import Path

RESULTS_DIR = Path("results")
ORDER = ["mlp", "cnn", "transformer"]

LABELS = {
    "mlp": "Shallow MLP",
    "cnn": "CNN",
    "transformer": "Transformer encoder",
}


def load_all():
    results = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        results.append(json.loads(path.read_text()))
    return sorted(
        results, key=lambda r: (ORDER.index(r["model"]), r["augment"])
    )


def main():
    results = load_all()
    if not results:
        raise SystemExit("no results found, run train.py and test.py first")

    lines = [
        "# Results",
        "",
        "All models trained on the 60,000 image MNIST training split and evaluated",
        "on the 10,000 image test split. The test split was never used for training.",
        "",
        "| Model | Augmented | Parameters | Epochs | Train time | Test accuracy | Errors |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in results:
        lines.append(
            "| {model} | {aug} | {params:,} | {epochs} | {secs:.1f}s | {acc:.2f}% | {errs:,} |".format(
                model=LABELS[r["model"]],
                aug="yes" if r["augment"] else "no",
                params=r["parameters"],
                epochs=r["epochs"],
                secs=r["train_seconds"],
                acc=r["test_accuracy"],
                errs=r["test_errors"],
            )
        )

    baseline = {r["model"]: r for r in results if not r["augment"]}
    augmented = {r["model"]: r for r in results if r["augment"]}
    if augmented:
        lines += ["", "## What augmentation bought", "", "| Model | Baseline | Augmented | Change |", "| --- | ---: | ---: | ---: |"]
        for name in ORDER:
            if name in baseline and name in augmented:
                before = baseline[name]["test_accuracy"]
                after = augmented[name]["test_accuracy"]
                lines.append(
                    f"| {LABELS[name]} | {before:.2f}% | {after:.2f}% | {after - before:+.2f} |"
                )

    lines += ["", "## Per-digit accuracy (baseline runs)", "", "| Model | " + " | ".join(str(d) for d in range(10)) + " |", "| --- | " + " | ".join("---:" for _ in range(10)) + " |"]
    for name in ORDER:
        if name in baseline:
            per = baseline[name]["per_digit_accuracy"]
            row = " | ".join(f"{per[str(d)]:.1f}" for d in range(10))
            lines.append(f"| {LABELS[name]} | {row} |")

    out = RESULTS_DIR / "RESULTS.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
