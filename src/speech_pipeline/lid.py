"""Pickle-free inference for the submitted RBF-SVM language identifier.

``models/lid_weights.npz`` holds the scaler statistics, support vectors, dual
coefficients, intercept and resolved ``gamma`` of the trained ``sklearn.svm.SVC``.
Evaluating the RBF decision function directly with NumPy reproduces
``SVC.decision_function`` (to ~1e-13) without unpickling untrusted code and
without pinning the scikit-learn version the model was trained with (1.6.1).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASS_NAMES = {0: "Hindi", 1: "English"}


@dataclass(frozen=True)
class LIDModel:
    support_vectors: np.ndarray
    dual_coef: np.ndarray
    intercept: float
    gamma: float
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    classes: tuple[int, int] = (0, 1)

    @classmethod
    def from_npz(cls, path: str | Path) -> LIDModel:
        with np.load(path, allow_pickle=False) as z:
            labels = tuple(int(c) for c in z["class_labels"])
            if len(labels) != 2:
                raise ValueError(f"expected a binary model, got classes {labels}")
            return cls(
                support_vectors=z["support_vectors"].astype(np.float64),
                dual_coef=z["dual_coef"][0].astype(np.float64),
                intercept=float(z["intercept"][0]),
                gamma=float(z["gamma_value"][0]),
                scaler_mean=z["scaler_mean"].astype(np.float64),
                scaler_scale=z["scaler_scale"].astype(np.float64),
                classes=labels,  # type: ignore[arg-type]
            )

    @property
    def feature_dim(self) -> int:
        return int(self.support_vectors.shape[1])

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.scaler_mean) / self.scaler_scale

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Signed distance to the boundary; positive means ``classes[1]`` (English)."""
        Xs = self.transform(X)
        if Xs.ndim != 2 or Xs.shape[1] != self.feature_dim:
            raise ValueError(f"expected shape (n, {self.feature_dim}), got {Xs.shape}")
        sv = self.support_vectors
        sq = (Xs**2).sum(1)[:, None] + (sv**2).sum(1)[None, :] - 2.0 * Xs @ sv.T
        kernel = np.exp(-self.gamma * np.maximum(sq, 0.0))
        return kernel @ self.dual_coef + self.intercept

    def predict(self, X: np.ndarray) -> np.ndarray:
        dec = self.decision_function(X)
        return np.where(dec > 0, self.classes[1], self.classes[0]).astype(np.int32)


def switch_events(preds: np.ndarray, times: np.ndarray) -> list[dict]:
    """Language switch points between consecutive frames (pipeline cell 5 logic)."""
    events: list[dict] = []
    if len(preds) == 0:
        return events
    prev = preds[0]
    for i in range(1, len(preds)):
        if preds[i] != prev:
            events.append(
                {
                    "time_s": round(float(times[i]), 3),
                    "from_lang": CLASS_NAMES.get(int(prev), str(prev)),
                    "to_lang": CLASS_NAMES.get(int(preds[i]), str(preds[i])),
                }
            )
            prev = preds[i]
    return events
