# xai-lens

Explanations for automated decisions that a reviewer, auditor or affected
person can read. Model-agnostic: anything exposed as `predict(X) -> scores`
can be explained, including black-box and vendor models.

Two command-line tools and a Python API, depending only on NumPy.

| Tool | What it does |
|---|---|
| `xai-importance` | Global view: which features the model relies on, by permutation importance |
| `xai-reasons` | Local view: why this one decision came out as it did, as Shapley-based reason codes |

## Install

```
pip install git+https://github.com/mohaiminulhasanSFC/xai-lens
```

## xai-importance

```
xai-importance --model model.json --data demo.csv --label flagged
```

```
baseline auc: 0.9026
drop in auc when each feature is shuffled (10 repeats):

  login_anomaly_score    +0.1937 +/- 0.0093  ##############################
  days_overdue           +0.0776 +/- 0.0045  ############
  prior_incidents        +0.0712 +/- 0.0044  ###########
  invoice_amount         +0.0440 +/- 0.0031  #######
  vendor_tenure_years    +0.0338 +/- 0.0024  #####
  approval_chain_length  +0.0034 +/- 0.0008  #
```

## xai-reasons

```
xai-reasons --model model.json --data demo.csv --row 7 --threshold 0.5
```

```
score    : 0.5660
baseline : 0.4483  (average score over reference data)
decision : POSITIVE at threshold 0.5

main factors:
  1. days_overdue = 40.4381 raised the score by 0.1323
  2. prior_incidents = 0 lowered the score by 0.1287
  3. login_anomaly_score = 0.2638 raised the score by 0.1181
  4. invoice_amount = 10107.9 lowered the score by 0.0278
```

The contributions of all features add up exactly to `score - baseline`, so the
explanation accounts for the whole decision. Add `--json` to store the
explanation next to the decision, for example in the audit log of
[resilience-monitor](https://github.com/mohaiminulhasanSFC/resilience-monitor).

## Python API (any model)

```python
from xailens import permutation_importance, explain

report = permutation_importance(predict, X, y,
                                metric="auc", feature_names=names)
why = explain(predict, X[i], background=X,
              feature_names=names, top=4)
```

`predict` must take a 2-D array and return one score per row.

## Model files for the command line

The CLI reads `linear-model-json/1`, the format written by
[fedenterprise](https://github.com/mohaiminulhasanSFC/fedenterprise):

```json
{"format": "linear-model-json/1", "link": "logistic",
 "features": ["a", "b"], "weights": [0.4, -1.2], "bias": 0.1,
 "mean": [0, 0], "std": [1, 1]}
```

## Notes on interpretation

- Permutation importance measures reliance of *this model* on a feature, not
  causal effect. Strongly correlated features share importance.
- Shapley values are estimated by sampling (Strumbelj & Kononenko, 2014);
  raise `--samples` for more stable numbers. They are relative to the reference
  data you supply.
- Explanations describe the model. They do not by themselves establish that a
  decision was correct or lawful.

## Research context

Part of the author's research on explainable AI for cloud-based enterprise
decision systems, following *"Explainable AI (XAI) models for cloud-based
business intelligence: Ensuring compliance and secure decision-making"*
(American Journal of Interdisciplinary Studies, 2023).

## Development

```
pip install -e . pytest
pytest
```

MIT License.
