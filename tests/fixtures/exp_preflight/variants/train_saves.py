"""Train a toy model that saves to a fixed path. Alone: python train_saves.py"""
import argparse
import json
import random
from pathlib import Path


def load_model(path):
    """Rebuild the model that main() saved in the file `path`."""
    return json.loads(Path(path).read_text())


def save(model, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(model))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default="data/train.txt")
    a = p.parse_args()

    rng = random.Random(a.seed)
    rows = Path(a.data).read_text().split()
    weight = 0.0
    for step in range(1, a.steps + 1):
        weight += a.lr * (rng.random() - 0.5)
    save({"width": a.width, "weight": weight, "rows": len(rows)}, "runs/model.json")


if __name__ == "__main__":
    main()
