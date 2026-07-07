"""Empirical privacy of a synthetic release.

Two complementary probes:

1. Memorisation geometry. Distance-to-closest-record (DCR) from each
   synthetic row to the generator's TRAINING data, benchmarked against the
   same distances computed from held-out real rows to the training data.
   If synthetic rows sit systematically closer to training rows than fresh
   real rows do, the generator is copying. Also the nearest-neighbour
   distance ratio (NNDR, d1/d2): values near 0 flag near-duplicates.

2. Membership inference. The default attack is the distance-based MIA used
   as a standard baseline in the synthetic-data literature (cf. the
   evaluation setups of Stadler et al., 2022, and Ganev et al., 2022):
   the adversary scores each candidate record by (minus) its distance to
   the nearest synthetic record; members (training rows) should sit closer
   to the release than non-members (held-out rows). Reported as attack
   AUC (0.5 = no leakage) and advantage (2*AUC - 1). A KDE variant scores
   candidates by synthetic-data log-density instead of nearest distance.

   Full shadow-model attacks (retraining the generator many times per
   target) are substantially stronger but cost hundreds of extra generator
   fits per cell of the sweep; the runner exposes this module so a
   shadow-model attack can be added for a focused subset of cells if the
   compute budget allows. The thesis states which attack produced each
   number.

All distances are computed in a MinMax-scaled one-hot space fit on the
training data, so no single wide-range column dominates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from .._preproc import make_tabular_preprocessor


def _embed(train, others, categorical, continuous):
    pre = make_tabular_preprocessor(categorical, continuous, scale="minmax")
    pre.fit(train[categorical + continuous])
    return [pre.transform(df[categorical + continuous]) for df in ([train] + others)]


def privacy_report(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    synth: pd.DataFrame,
    categorical: list[str],
    continuous: list[str],
    seed: int = 0,
    max_n: int = 10000,
) -> dict:
    rng = np.random.default_rng(seed)
    train_s = train.sample(min(len(train), max_n), random_state=seed)
    hold_s = holdout.sample(min(len(holdout), max_n), random_state=seed)
    synth_s = synth.sample(min(len(synth), max_n), random_state=seed)

    X_train, X_hold, X_synth = _embed(
        train_s, [hold_s, synth_s], categorical, continuous
    )

    # --- memorisation: synth -> train distances vs holdout -> train ---
    nn_train = NearestNeighbors(n_neighbors=2).fit(X_train)
    d_synth, _ = nn_train.kneighbors(X_synth)
    d_hold, _ = nn_train.kneighbors(X_hold)
    dcr_synth = d_synth[:, 0]
    dcr_hold = d_hold[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        nndr = np.where(d_synth[:, 1] > 0, d_synth[:, 0] / d_synth[:, 1], 0.0)

    # --- distance-based MIA: candidates scored by proximity to release ---
    m = min(len(train_s), len(hold_s))
    members = train_s.sample(m, random_state=seed)
    nonmembers = hold_s.sample(m, random_state=seed + 1)
    X_m, X_nm = _embed(train_s, [members, nonmembers], categorical, continuous)[1:]
    nn_synth = NearestNeighbors(n_neighbors=1).fit(X_synth)
    s_m = -nn_synth.kneighbors(X_m)[0][:, 0]
    s_nm = -nn_synth.kneighbors(X_nm)[0][:, 0]
    y = np.r_[np.ones(m), np.zeros(m)]
    scores = np.r_[s_m, s_nm]
    # ties (exact copies both sides) get random micro-jitter for a defined AUC
    scores = scores + rng.normal(0, 1e-12, scores.shape)
    mia_auc = float(roc_auc_score(y, scores))

    return {
        "dcr_synth_median": float(np.median(dcr_synth)),
        "dcr_synth_p05": float(np.quantile(dcr_synth, 0.05)),
        "dcr_holdout_median": float(np.median(dcr_hold)),
        "dcr_ratio_median": float(
            np.median(dcr_synth) / max(np.median(dcr_hold), 1e-12)
        ),
        "share_exact_copies": float((dcr_synth <= 1e-9).mean()),
        "nndr_median": float(np.median(nndr)),
        "mia_auc": mia_auc,
        "mia_advantage": float(2 * mia_auc - 1),
        "mia_attack": "distance-to-release (baseline); see module docstring",
    }
