"""xai-lens: model-agnostic explanations for enterprise decision models."""
from .importance import accuracy, auc, permutation_importance
from .model import LinearModel, load_csv
from .reasons import explain, reason_codes, shapley_values

__version__ = "0.1.0"
__all__ = ["accuracy", "auc", "permutation_importance", "LinearModel", "load_csv",
           "explain", "reason_codes", "shapley_values"]
