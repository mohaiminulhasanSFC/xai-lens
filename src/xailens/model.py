"""Shared helpers: portable linear-model JSON and CSV loading.

The explanation functions in this package accept any ``predict(X) -> scores``
callable. The command-line tools need a concrete model file, so they read the
small ``linear-model-json/1`` format (also written by the fedenterprise
package)::

    {"format": "linear-model-json/1", "link": "logistic",
     "features": ["a", "b"], "weights": [0.4, -1.2], "bias": 0.1,
     "mean": [0, 0], "std": [1, 1]}

``score = link(((x - mean) / std) . weights + bias)``; ``mean``/``std`` are optional.
"""
from __future__ import annotations

import csv
import json
from typing import List, Optional, Sequence, Tuple

import numpy as np


class LinearModel:
    def __init__(self, features, weights, bias=0.0, mean=None, std=None, link="logistic"):
        self.features = list(features)
        self.weights = np.asarray(weights, dtype=float)
        self.bias = float(bias)
        d = len(self.features)
        self.mean = np.zeros(d) if mean is None else np.asarray(mean, dtype=float)
        self.std = np.ones(d) if std is None else np.asarray(std, dtype=float)
        if link not in ("logistic", "identity"):
            raise ValueError("link must be 'logistic' or 'identity'")
        self.link = link
        if not (len(self.weights) == len(self.mean) == len(self.std) == d):
            raise ValueError("features, weights, mean and std must have equal length")

    @classmethod
    def load(cls, path: str) -> "LinearModel":
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        return cls(raw["features"], raw["weights"], raw.get("bias", 0.0),
                   raw.get("mean"), raw.get("std"), raw.get("link", "logistic"))

    def margin(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return ((X - self.mean) / self.std) @ self.weights + self.bias

    def predict(self, X) -> np.ndarray:
        z = self.margin(X)
        if self.link == "identity":
            return z
        return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def load_csv(path: str, features: Sequence[str], label: Optional[str] = None
             ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Read the feature columns (and optionally a 0/1 label) from a CSV file."""
    X: List[List[float]] = []
    y: List[float] = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        missing = [c for c in [*features, *([label] if label else [])] if c not in cols]
        if missing:
            raise ValueError(f"columns not found in {path}: {missing}")
        for line, row in enumerate(reader, start=2):
            try:
                X.append([float(row[f]) for f in features])
                if label:
                    y.append(float(row[label]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path} line {line}: non-numeric value ({exc})") from None
    if not X:
        raise ValueError(f"{path} has no data rows")
    return np.array(X), (np.array(y) if label else None)
