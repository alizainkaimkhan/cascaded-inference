"""Escalation rules fit on the calibration split and applied unchanged to an evaluation split.

Risk-controlled threshold
-------------------------
`tune_threshold` picks, on the calibration split, the most permissive confidence cut-off c
whose kept answers (confidence >= c) reach a target accuracy, e.g. 0.90. The same c is then
applied to the test split. This is an EMPIRICAL accuracy target: nothing guarantees the test
split meets it, which is why the analysis reports how often it does under resampling. Methods
with formal finite-sample guarantees (e.g. selection with guaranteed risk, conformal risk
control) would need a confidence-adjusted target and are out of scope here.

A tuned threshold depends only on how confidence ORDERS the calibration items, so it is
nearly unaffected by temperature scaling; it is meaningful for any monotone score.

Two-feature combiner
--------------------
`LogisticCombiner` is a Platt-style logistic regression of small-model correctness on two
features, the option-probability log-odds and permutation agreement, fit on the calibration
split. Its output is a probability of being correct, so it is both a new RANKING score (it
can reorder items, unlike temperature scaling) and calibrated by construction.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Risk-controlled threshold
# ---------------------------------------------------------------------------

def kept_accuracy_curve(conf, correct) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each distinct confidence value v (descending): share kept (conf >= v) and the
    accuracy of the kept answers. Items with equal confidence are always kept together."""
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    order = np.argsort(-conf, kind="stable")
    c, y = conf[order], correct[order]
    last = np.r_[c[1:] != c[:-1], True]          # last index of each tie group
    k = np.flatnonzero(last) + 1                  # items kept if the cut-off is that value
    hits = np.cumsum(y)[last]
    return c[last], k / len(c), hits / k


def tune_threshold(conf, correct, target: float) -> float:
    """Most permissive cut-off c with accuracy(conf >= c) >= target on these items.
    Returns +inf (escalate everything) if no cut-off reaches the target."""
    values, _, acc = kept_accuracy_curve(conf, correct)
    ok = np.flatnonzero(acc >= target)
    return float(values[ok[-1]]) if len(ok) else float("inf")


def apply_threshold(conf, small_correct, frontier_correct, c: float) -> dict:
    conf = np.asarray(conf, float)
    s = np.asarray(small_correct, float)
    f = np.asarray(frontier_correct, float)
    kept = conf >= c
    return {
        "call_rate": float(1 - kept.mean()),
        "kept_accuracy": float(s[kept].mean()) if kept.any() else float("nan"),
        "system_accuracy": float(np.where(kept, s, f).mean()),
    }


# ---------------------------------------------------------------------------
# Two-feature logistic combiner
# ---------------------------------------------------------------------------

class LogisticCombiner:
    """Logistic regression fit by Newton's method (no scikit-learn dependency).

    Features are standardised with calibration-split statistics; a small L2 penalty on the
    weights (not the intercept) keeps the fit stable if a feature is nearly constant."""

    def __init__(self, l2: float = 1e-3, max_iter: int = 100, tol: float = 1e-10):
        self.l2, self.max_iter, self.tol = l2, max_iter, tol

    def _design(self, X):
        Z = (np.asarray(X, float) - self.mu_) / self.sd_
        return np.column_stack([np.ones(len(Z)), Z])

    def fit(self, X, y) -> "LogisticCombiner":
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.mu_ = X.mean(axis=0)
        self.sd_ = np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
        A = self._design(X)
        w = np.zeros(A.shape[1])
        pen = np.r_[0.0, np.full(A.shape[1] - 1, self.l2 * len(y))]
        for _ in range(self.max_iter):
            p = 1 / (1 + np.exp(-(A @ w)))
            grad = A.T @ (p - y) + pen * w
            H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(pen)
            step = np.linalg.solve(H, grad)
            w -= step
            if np.max(np.abs(step)) < self.tol:
                break
        self.coef_ = w
        return self

    def decision_function(self, X) -> np.ndarray:
        return self._design(X) @ self.coef_

    def predict_proba(self, X) -> np.ndarray:
        return 1 / (1 + np.exp(-self.decision_function(X)))
