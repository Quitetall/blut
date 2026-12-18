"""Write made-up digit images to data/: python make_data.py

Each class is a fixed random pattern plus noise, stored as 0 to 255 like real
images, so the scripts run anywhere. Replace data/ with real images to measure
something.
"""
from pathlib import Path

import numpy as np


def images(rng, patterns, n):
    y = rng.integers(0, 10, n)
    x = patterns[y] + rng.normal(0, 60, (n, 28, 28))
    return np.clip(x, 0, 255).astype(np.uint8), y


def main():
    rng = np.random.default_rng(0)
    patterns = rng.uniform(0, 255, (10, 28, 28))
    Path("data").mkdir(exist_ok=True)
    for name, n in [("train", 60000), ("test", 10000)]:
        x, y = images(rng, patterns, n)
        np.savez(f"data/{name}.npz", x=x, y=y)
        print(f"data/{name}.npz  {n} images")


if __name__ == "__main__":
    main()
