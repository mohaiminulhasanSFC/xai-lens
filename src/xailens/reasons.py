"""xai-reasons - per-decision explanations and plain-language reason codes.

Estimates Shapley values for a single prediction by permutation sampling
(Strumbelj & Kononenko, 2014): how much each feature moved this decision away
from the average decision. The contributions always add up exactly to
``score - baseline``, and are turned into ranked reason codes that a reviewer,
auditor or affected person can read.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .model import LinearModel, load_csv


def shapley_values(
    predict: Callable[[np.ndarray], np.ndarray],
    x,
    background,
    n_samples: int = 200,
    seed: int = 0,
) -> Dict:
    """Sampled Shapley values for instance ``x`` against ``background`` rows.

    Each sample draws one background row and one feature ordering, then
    switches features from the background value to the instance value one at a
    time, crediting each feature with the change in the model output.
    """
    x = np.asarray(x, dtype=float).ravel()
    background = np.atleast_2d(np.asarray(background, dtype=float))
    d = len(x)
    rng = np.random.default_rng(seed)
    phi = np.zeros(d)
    base = 0.0
    for _ in range(n_samples):
        z = background[rng.integers(len(background))]
        perm = rng.permutation(d)
        rows = np.tile(z, (d + 1, 1))
        for k, j in enumerate(perm):
            rows[k + 1:, j] = x[j]
        out = np.asarray(predict(rows), dtype=float)
        phi[perm] += np.diff(out)
        base += out[0]
    return {"values": phi / n_samples, "baseline": base / n_samples,
            "score": float(np.asarray(predict(x[None, :]), dtype=float)[0])}


def reason_codes(explanation: Dict, feature_names: Sequence[str], x, top: int = 4) -> List[Dict]:
    """Rank features by absolute contribution and describe each one."""
    phi = np.asarray(explanation["values"])
    x = np.asarray(x, dtype=float).ravel()
    order = np.argsort(-np.abs(phi))[:top]
    return [{
        "rank": r + 1,
        "feature": feature_names[j],
        "value": float(x[j]),
        "contribution": float(phi[j]),
        "direction": "raised" if phi[j] > 0 else "lowered",
    } for r, j in enumerate(order) if phi[j] != 0]


def render(explanation: Dict, codes: List[Dict], threshold: Optional[float] = None) -> str:
    lines = [f"score    : {explanation['score']:.4f}",
             f"baseline : {explanation['baseline']:.4f}  (average score over reference data)"]
    if threshold is not None:
        outcome = "POSITIVE" if explanation["score"] >= threshold else "NEGATIVE"
        lines.append(f"decision : {outcome} at threshold {threshold:g}")
    lines += ["", "main factors:"]
    for c in codes:
        lines.append(f"  {c['rank']}. {c['feature']} = {c['value']:g} "
                     f"{c['direction']} the score by {abs(c['contribution']):.4f}")
    return "\n".join(lines)


def explain(predict, x, background, feature_names, n_samples=200, top=4, seed=0) -> Dict:
    """One call: Shapley values plus reason codes, JSON-serialisable."""
    e = shapley_values(predict, x, background, n_samples, seed)
    return {
        "score": e["score"],
        "baseline": float(e["baseline"]),
        "contributions": {n: float(v) for n, v in zip(feature_names, e["values"])},
        "reasons": reason_codes(e, feature_names, x, top),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="xai-reasons", description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="linear-model-json file")
    p.add_argument("--data", required=True, help="CSV used as reference population")
    p.add_argument("--row", type=int, required=True, help="data row to explain (first row is 1)")
    p.add_argument("--top", type=int, default=4)
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--threshold", type=float, help="decision threshold to report against")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    try:
        model = LinearModel.load(args.model)
        X, _ = load_csv(args.data, model.features)
        if not 1 <= args.row <= len(X):
            raise ValueError(f"--row must be between 1 and {len(X)}")
        x = X[args.row - 1]
        e = shapley_values(model.predict, x, X, args.samples, args.seed)
        codes = reason_codes(e, model.features, x, args.top)
    except (ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({
            "row": args.row, "score": e["score"], "baseline": float(e["baseline"]),
            "contributions": {n: float(v) for n, v in zip(model.features, e["values"])},
            "reasons": codes}, indent=2))
    else:
        print(render(e, codes, args.threshold))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
