"""Train a digit classifier. Alone: python train.py --steps 3000 --out out"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class Net(nn.Module):
    """Takes images as stored, 0 to 255. Scaling is part of the model."""

    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Unflatten(1, (1, 28)),
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 7 * 7, width), nn.ReLU(), nn.Linear(width, 10))

    def forward(self, x):
        return self.layers(x / 255)


def load_model(path):
    """Rebuild the model that main() saved in the directory `path`."""
    saved = torch.load(Path(path) / "model.pt", map_location="cpu")
    net = Net(saved["width"])
    net.load_state_dict(saved["model"])
    return net.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default="data/train.npz")
    p.add_argument("--out", default="out")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(a.data)
    x = torch.tensor(d["x"], dtype=torch.float32, device=device)
    y = torch.tensor(d["y"], dtype=torch.long, device=device)
    net = Net(a.width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)

    for step in range(1, a.steps + 1):
        batch = torch.randint(len(x), (256,), device=device)
        loss = nn.functional.cross_entropy(net(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 10 == 0:
            print("BLUT_METRIC", json.dumps({"step": step, "total": a.steps, "loss": loss.item()}), flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "width": a.width}, out / "model.pt")


if __name__ == "__main__":
    main()
