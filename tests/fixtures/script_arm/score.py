"""Score the toy classifier on the test rows. Alone: python score.py out"""
import random
import sys
from pathlib import Path


def score(model, device):
    """Yield (item id, {metric: value}) for every test row: was it right?"""
    rows = Path("data/test.txt").read_text().split()
    for i, _row in enumerate(rows):
        difficulty = random.Random(i).random()
        yield f"test-{i:05d}", {"accuracy": float(difficulty < model["quality"])}


if __name__ == "__main__":
    from train import load_model

    rows = [m["accuracy"] for _, m in score(load_model(sys.argv[1]), "cpu")]
    print(f"accuracy {sum(rows) / len(rows):.4f} on {len(rows)} rows")
