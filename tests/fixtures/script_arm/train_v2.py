"""Train a better toy classifier. Alone: python train.py --steps 300 --out out

The standard-library twin of examples/script-arm/train.py, for CI, which has
no torch. Its accuracy is GAIN above a base, plus SPREAD of seed noise; the
tests make arms by editing those two lines, as a person edits a script.
"""
import argparse
import json
import random
import sys
from pathlib import Path

GAIN = 0.01
SPREAD = 0.0003


def load_model(path):
    """Rebuild the model that main() saved in the folder `path`."""
    return json.loads((Path(path) / "model.json").read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default="data/train.txt")
    p.add_argument("--out", default="out")
    a = p.parse_args()

    rng = random.Random(a.seed)
    rows = Path(a.data).read_text().split()
    for step in range(1, a.steps + 1):
        if step % 10 == 0:
            line = {"step": step, "total": a.steps, "loss": 1.0 / step}
            print("BLUT_METRIC", json.dumps(line), flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    quality = 0.7 + GAIN + SPREAD * rng.gauss(0.0, 1.0)
    model = {"quality": quality, "rows": len(rows), "argv": sys.argv[1:]}
    (out / "model.json").write_text(json.dumps(model))


if __name__ == "__main__":
    main()
