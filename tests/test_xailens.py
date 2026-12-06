import math

import numpy as np

from xailens import LinearModel, auc, explain, permutation_importance, shapley_values


def _setup(seed=0, n=2000):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    model = LinearModel(["strong", "weak", "noise"], [3.0, 0.7, 0.0])
    y = (rng.random(n) < model.predict(X)).astype(float)
    return model, X, y


def test_auc_known_values():
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert math.isclose(auc([0, 1, 0, 1], [0.1, 0.4, 0.35, 0.8]), 1.0)
    assert math.isclose(auc([1, 0, 1, 0], [0.1, 0.4, 0.35, 0.8]), 0.0)


def test_permutation_importance_ranks_features():
    model, X, y = _setup()
    rep = permutation_importance(model.predict, X, y, feature_names=model.features)
    by = {r["feature"]: r["importance"] for r in rep["features"]}
    assert rep["features"][0]["feature"] == "strong"
    assert by["strong"] > by["weak"] > 0
    assert abs(by["noise"]) < 1e-12  # the model ignores it entirely


def test_shapley_values_sum_to_score_minus_baseline():
    model, X, _ = _setup()
    e = shapley_values(model.predict, X[0], X, n_samples=50, seed=1)
    assert math.isclose(e["values"].sum(), e["score"] - e["baseline"], abs_tol=1e-9)


def test_shapley_exact_for_linear_model():
    model = LinearModel(["a", "b"], [2.0, -1.0], bias=0.5, link="identity")
    x, z = np.array([3.0, 4.0]), np.array([[1.0, 1.0]])
    e = shapley_values(model.predict, x, z, n_samples=20)
    assert np.allclose(e["values"], [2.0 * (3 - 1), -1.0 * (4 - 1)])


def test_reason_codes_are_ordered_and_serialisable():
    model, X, _ = _setup()
    out = explain(model.predict, np.array([2.0, 0.1, 5.0]), X, model.features, top=2)
    assert out["reasons"][0]["feature"] == "strong"
    assert out["reasons"][0]["direction"] == "raised"
    assert len(out["reasons"]) == 2
