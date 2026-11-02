from __future__ import annotations

import numpy as np


class EnsemblePredictor:
    """
    Supports weighted ensemble probabilities for 3-4 models
    (XGB, RF, LR, LGB, etc.).
    """

    def __init__(self, models, weights=None):
        self.models = models or {}
        n = len(self.models)

        if n == 0:
            self.weights = {}
            return

        if weights is None:
            self.weights = {k: 1.0 / n for k in self.models}
        else:
            cleaned = {k: float(weights.get(k, 0.0)) for k in self.models}
            total = sum(cleaned.values())

            if total <= 0:
                self.weights = {k: 1.0 / n for k in self.models}
            else:
                self.weights = {k: v / total for k, v in cleaned.items()}

    def predict_proba(self, X):
        if not self.models:
            raise ValueError("EnsemblePredictor has no models loaded.")

        preds = np.zeros(len(X), dtype=float)

        for name, mdl in self.models.items():
            w = float(self.weights.get(name, 0.0))
            if w == 0.0:
                continue

            if not hasattr(mdl, "predict_proba"):
                raise AttributeError(f"Model '{name}' does not support predict_proba().")

            model_proba = mdl.predict_proba(X)

            if model_proba.ndim != 2 or model_proba.shape[1] < 2:
                raise ValueError(
                    f"Model '{name}' returned invalid predict_proba shape: {model_proba.shape}"
                )

            preds += model_proba[:, 1] * w

        preds = np.clip(preds, 0.0, 1.0)
        return np.column_stack([1.0 - preds, preds])

    def predict(self, X, threshold=0.50):
        proba = self.predict_proba(X)[:, 1]
        return (proba >= float(threshold)).astype(int)