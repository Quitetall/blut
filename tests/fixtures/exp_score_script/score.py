"""Score a digit classifier on the test images. Alone: python score.py out"""
import sys

import numpy as np
import torch


def score(model, device):
    """Yield (item id, {metric: value}) for every test image."""
    d = np.load("data/test.npz")
    x = torch.tensor(d["x"], dtype=torch.float32, device=device)
    for start in range(0, len(x), 64):
        with torch.no_grad():
            predicted = model(x[start:start + 64]).argmax(1).tolist()
        for i, p in enumerate(predicted, start):
            yield f"test-{i:05d}", {"accuracy": float(p == d["y"][i])}


if __name__ == "__main__":
    from train import load_model

    rows = [m["accuracy"] for _, m in score(load_model(sys.argv[1]), "cpu")]
    print(f"accuracy {sum(rows) / len(rows):.4f} on {len(rows)} images")
