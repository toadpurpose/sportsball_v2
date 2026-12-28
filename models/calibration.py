from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.calibration import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


def devol_two_way_probs(prob_a: np.ndarray, prob_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize two-sided implied/contract probabilities to remove overround/vig."""
    a = np.clip(np.asarray(prob_a, dtype=float), 1e-6, 1.0 - 1e-6)
    b = np.clip(np.asarray(prob_b, dtype=float), 1e-6, 1.0 - 1e-6)
    total = a + b
    return a / total, b / total


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute binned Expected Calibration Error (ECE)."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        if not np.any(mask):
            continue
        ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


@dataclass
class ProbabilityCalibrator:
    """Fit-on-cal-split probability calibrator supporting sigmoid (Platt) and isotonic."""

    method: str = "sigmoid"  # "sigmoid" | "isotonic"
    _calibrator: Any = None

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        p = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype=int)
        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
            iso.fit(p, y)
            self._calibrator = iso
        elif self.method == "sigmoid":
            logits = np.log(p / (1.0 - p)).reshape(-1, 1)
            lr = LogisticRegression()
            lr.fit(logits, y)
            self._calibrator = lr
        else:
            raise ValueError(f"Unsupported calibration method: {self.method!r}")
        return self

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        if self._calibrator is None:
            raise RuntimeError("ProbabilityCalibrator must be fitted before calling predict_proba.")
        p = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
        if self.method == "isotonic":
            out = self._calibrator.predict(p)
        else:
            logits = np.log(p / (1.0 - p)).reshape(-1, 1)
            out = self._calibrator.predict_proba(logits)[:, 1]
        return np.clip(np.asarray(out, dtype=float), 1e-6, 1.0 - 1e-6)

    def evaluate(self, raw_probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
        cal_p = self.predict_proba(raw_probs)
        y = np.asarray(y_true, dtype=int)
        return {
            "brier": float(brier_score_loss(y, cal_p)),
            "logloss": float(log_loss(y, cal_p)),
            "ece": expected_calibration_error(y, cal_p),
        }