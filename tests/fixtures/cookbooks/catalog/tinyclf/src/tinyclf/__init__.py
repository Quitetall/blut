# SPDX-License-Identifier: Apache-2.0
"""Nearest-centroid classifier for small tables. A row is (id, label, [x, ...])."""
import csv
import json


def fit(rows, shrink=0.0):
    """Returns {label: centroid}, each pulled `shrink` of the way towards the mean."""
    groups = {}
    for _, label, x in rows:
        groups.setdefault(label, []).append(x)
    everything = [x for _, _, x in rows]
    mean = [sum(col) / len(col) for col in zip(*everything)]
    model = {}
    for label, xs in groups.items():
        centroid = [sum(col) / len(col) for col in zip(*xs)]
        model[label] = [(1 - shrink) * c + shrink * m for c, m in zip(centroid, mean)]
    return model


def predict(model, x):
    """The label whose centroid is nearest to x."""
    return min(sorted(model), key=lambda k: sum((a - b) ** 2 for a, b in zip(model[k], x)))


def read_rows(path):
    with open(path, newline="") as f:
        return [(r[0], r[1], [float(v) for v in r[2:]]) for r in csv.reader(f)]


def train(data, model, shrink=0.0):
    """Fit the CSV file `data` and write the model to the file `model`."""
    with open(model, "w") as f:
        json.dump(fit(read_rows(data), shrink), f)


def score(model, data, items):
    """Write one line per row of `data` to the file `items`: was the model right?"""
    with open(model) as f:
        fitted = json.load(f)
    with open(items, "w") as f:
        for row_id, label, x in read_rows(data):
            right = float(predict(fitted, x) == label)
            f.write(json.dumps({"id": row_id, "scores": {"accuracy": right}}) + "\n")
