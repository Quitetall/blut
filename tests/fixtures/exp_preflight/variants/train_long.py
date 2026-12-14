"""Train a toy model. Alone: python train.py --steps 300 --out out"""
import argparse
import json
import random
from pathlib import Path


def load_model(path):
    """Rebuild the model that main() saved in the folder `path`."""
    return json.loads((Path(path) / "model.json").read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default="data/train.txt")
    p.add_argument("--out", default="out")
    a = p.parse_args()

    rng = random.Random(a.seed)
    rows = Path(a.data).read_text().split()
    weight = 0.0
    import time

    for step in range(1, 100001):
        time.sleep(0.01)
        weight += a.lr * (rng.random() - 0.5)
        if step % 10 == 0:
            line = {"step": step, "total": 100000, "loss": 1.0 / step}
            print("BLUT_METRIC", json.dumps(line), flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = {"width": a.width, "weight": weight, "rows": len(rows)}
    (out / "model.json").write_text(json.dumps(model))


if __name__ == "__main__":
    main()
