"""Fairness overlay.

Given downstream predictions on the REAL test set and the protected
attribute, compute:

* per-group AUROC, recall (TPR), FPR, selection rate, base rate, n;
* equalized-odds difference: max over {TPR, FPR} of (max_g - min_g)
  (Hardt et al., 2016; same definition as fairlearn's
  equalized_odds_difference);
* demographic-parity difference: max_g selection rate - min_g;
* focal gaps: AUROC(focal) - AUROC(rest), recall(focal) - recall(rest);
* representation ratio: focal group share in the SYNTHETIC data divided by
  its share in the real training data (the Ganev et al. size-distribution
  effect; < 1 means the generator shrinks the minority).

Robin Hood / Matthew classification is not done here: it needs the
epsilon=inf baseline of the same family, so it lives in
experiments/aggregate.py where all runs are visible.

Groups smaller than ``min_group_n`` in the test set are excluded from the
max/min difference metrics (their rates are noise) but still reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _rate(x: np.ndarray) -> float:
    return float(x.mean()) if len(x) else float("nan")


def _group_stats(y_true, y_prob, y_pred) -> dict:
    pos, neg = y_true == 1, y_true == 0
    auroc = (
        float(roc_auc_score(y_true, y_prob))
        if len(np.unique(y_true)) == 2
        else float("nan")
    )
    return {
        "n": int(len(y_true)),
        "base_rate": _rate(y_true),
        "auroc": auroc,
        "recall": _rate(y_pred[pos]) if pos.any() else float("nan"),
        "fpr": _rate(y_pred[neg]) if neg.any() else float("nan"),
        "selection_rate": _rate(y_pred),
    }


def fairness_report(
    test_df: pd.DataFrame,
    y_prob: np.ndarray,
    target: str,
    attribute: str,
    focal_group: str,
    synth_df: pd.DataFrame | None = None,
    train_df: pd.DataFrame | None = None,
    threshold: float = 0.5,
    min_group_n: int = 30,
) -> dict:
    y_true = test_df[target].to_numpy()
    y_pred = (y_prob >= threshold).astype(int)
    groups = test_df[attribute].astype(str).to_numpy()

    per_group = {
        g: _group_stats(y_true[groups == g], y_prob[groups == g], y_pred[groups == g])
        for g in np.unique(groups)
    }
    big = {g: s for g, s in per_group.items() if s["n"] >= min_group_n}

    def spread(key: str) -> float:
        vals = [s[key] for s in big.values() if np.isfinite(s[key])]
        return float(max(vals) - min(vals)) if len(vals) >= 2 else float("nan")

    eo_diff = float(np.nanmax([spread("recall"), spread("fpr")]))
    dp_diff = spread("selection_rate")

    focal_mask = groups == str(focal_group)
    rest_mask = ~focal_mask
    focal = _group_stats(y_true[focal_mask], y_prob[focal_mask], y_pred[focal_mask])
    rest = _group_stats(y_true[rest_mask], y_prob[rest_mask], y_pred[rest_mask])

    out = {
        "attribute": attribute,
        "focal_group": str(focal_group),
        "eo_diff": eo_diff,
        "dp_diff": dp_diff,
        "focal_auroc": focal["auroc"],
        "rest_auroc": rest["auroc"],
        "gap_auroc": focal["auroc"] - rest["auroc"],
        "gap_recall": focal["recall"] - rest["recall"],
        "focal_test_n": focal["n"],
        "per_group": per_group,
    }

    if synth_df is not None and train_df is not None:
        share_real = _rate((train_df[attribute].astype(str) == str(focal_group)).to_numpy())
        share_synth = _rate((synth_df[attribute].astype(str) == str(focal_group)).to_numpy())
        out["focal_share_real"] = share_real
        out["focal_share_synth"] = share_synth
        out["representation_ratio"] = (
            share_synth / share_real if share_real > 0 else float("nan")
        )
    return out
