"""Downstream utility: TSTR vs TRTR.

TRTR (train real / test real) is the ceiling; TSTR (train synthetic / test
real) is what a consumer of the synthetic release would get. The headline
utility number of the thesis is the TRTR - TSTR AUROC gap as a function of
epsilon. All models are evaluated on the SAME held-out real test set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from .._preproc import make_tabular_preprocessor


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        ece += m.mean() * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def _make_model(kind: str, categorical, continuous, seed: int):
    pre = make_tabular_preprocessor(categorical, continuous)
    if kind == "gbm":
        clf = HistGradientBoostingClassifier(random_state=seed)
    elif kind == "logreg":
        clf = LogisticRegression(max_iter=2000, random_state=seed)
    else:
        raise ValueError(f"unknown downstream model {kind!r}")
    return Pipeline([("pre", pre), ("clf", clf)])


def score_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    single_class = len(np.unique(y_true)) < 2
    return {
        "auroc": float("nan") if single_class else float(roc_auc_score(y_true, y_prob)),
        "auprc": float("nan")
        if single_class
        else float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
    }


def evaluate_downstream(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str,
    categorical: list[str],
    continuous: list[str],
    model: str = "gbm",
    seed: int = 0,
) -> tuple[dict, np.ndarray]:
    """Fit on train_df, score on test_df. Returns (metrics, test probs).

    Degenerate synthetic training sets (a single target class, which can
    happen at very low epsilon) are handled by predicting the constant
    class probability rather than crashing: that IS the utility of such a
    release and should be recorded as data, not as an error.
    """
    y_tr = train_df[target].to_numpy()
    y_te = test_df[target].to_numpy()
    if len(np.unique(y_tr)) < 2:
        p = float(y_tr.mean()) if len(y_tr) else 0.5
        y_prob = np.full(len(test_df), p)
        return score_predictions(y_te, y_prob), y_prob
    pipe = _make_model(model, categorical, continuous, seed)
    pipe.fit(train_df[categorical + continuous], y_tr)
    y_prob = pipe.predict_proba(test_df[categorical + continuous])[:, 1]
    return score_predictions(y_te, y_prob), y_prob
