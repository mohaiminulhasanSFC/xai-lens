"""xai-importance - model-agnostic global feature importance.

Permutation importance: shuffle one feature at a time and measure how much the
model's performance drops. Works with any model exposed as a
``predict(X) -> scores`` function, so it can audit black-box and vendor models.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .model import LinearModel, load_csv


def _rank(a: np.ndarray) -> np.ndarray:
    """Ranks starting at 1, ties receive their average rank."""
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    ranks[order] = np.arange(1, len(a) + 1)
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=ranks) / counts)[inv]


def auc(y, scores) -> float:
    """Area under the ROC curve (probability a positive outranks a negative)."""
    y = np.asarray(y) == 1
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        raise ValueError("AUC needs both classes present")
    return float((_rank(np.asarray(scores, dtype=float))[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def accuracy(y, scores) -> float:
    return float(np.mean((np.asarray(scores) >= 0.5) == (np.asarray(y) == 1)))


METRICS: Dict[str, Callable] = {"auc": auc, "accuracy": accuracy}


def permutation_importance(
    predict: Callable[[np.ndarray], np.ndarray],
    X,
    y,
    metric: str = "auc",
    n_repeats: int = 10,
    seed: int = 0,
    feature_names: Optional[Sequence[str]] = None,
) -> Dict:
    """Return the baseline score and, per feature, the mean and standard
    deviation of the score drop over ``n_repeats`` shuffles (largest first)."""
    X = np.asarray(X, dtype=float)
    score = METRICS[metric]
    rng = np.random.default_rng(seed)
    names = list(feature_names) if feature_names else [f"x{i}" for i in range(X.shape[1])]
    baseline = score(y, predict(X))
    rows: List[Dict] = []
    for j, name in enumerate(names):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(baseline - score(y, predict(Xp)))
        rows.append({"feature": name, "importance": float(np.mean(drops)),
                     "std": float(np.std(drops))})
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return {"metric": metric, "baseline": float(baseline), "n_repeats": n_repeats,
            "features": rows}


def render(report: Dict) -> str:
    top = max((r["importance"] for r in report["features"]), default=0.0)
    width = max(len(r["feature"]) for r in report["features"])
    lines = [f"baseline {report['metric']}: {report['baseline']:.4f}",
             f"drop in {report['metric']} when each feature is shuffled "
             f"({report['n_repeats']} repeats):", ""]
    for r in report["features"]:
        bar = "#" * int(round(30 * max(r["importance"], 0) / top)) if top > 0 else ""
        lines.append(f"  {r['feature']:<{width}}  {r['importance']:+.4f} +/- {r['std']:.4f}  {bar}")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="xai-importance", description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="linear-model-json file")
    p.add_argument("--data", required=True, help="CSV with the model's features")
    p.add_argument("--label", required=True, help="0/1 outcome column")
    p.add_argument("--metric", choices=sorted(METRICS), default="auc")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    try:
        model = LinearModel.load(args.model)
        X, y = load_csv(args.data, model.features, args.label)
        report = permutation_importance(model.predict, X, y, args.metric, args.repeats,
                                        args.seed, model.features)
    except (ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
