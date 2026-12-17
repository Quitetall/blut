"""Score the toy model. Alone: python score.py out"""
import sys
from pathlib import Path

# The preflight must never store or print this value.
SENTINEL = 0.123456


def score(model, device):
    """Yield (item id, {metric: value}) for every test row."""
    import time

    time.sleep(3600)
    rows = Path("data/test.txt").read_text().split()
    for i, _row in enumerate(rows):
        yield f"test-{i:05d}", {"accuracy": SENTINEL}


if __name__ == "__main__":
    from train import load_model

    total = sum(m["accuracy"] for _, m in score(load_model(sys.argv[1]), "cpu"))
    print(f"accuracy {total}")
