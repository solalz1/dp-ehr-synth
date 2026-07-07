"""Statistical fidelity of the synthetic release.

Four views, coarse to fine:
* per-column marginals: total-variation distance (categorical + binned
  continuous) and standardised 1-Wasserstein (continuous);
* pairwise structure: mean absolute delta of mixed association matrices
  (Pearson |r| for num-num, Cramer's V for cat-cat, correlation ratio eta
  for cat-num);
* global distinguishability: propensity pMSE and a cross-validated
  detection AUC (0.5 = indistinguishable from real).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from .._preproc import make_tabular_preprocessor


# ---------- marginals ----------

def _tvd_categorical(a: pd.Series, b: pd.Series) -> float:
    cats = sorted(set(a.astype(str)) | set(b.astype(str)))
    pa = a.astype(str).value_counts(normalize=True).reindex(cats).fillna(0)
    pb = b.astype(str).value_counts(normalize=True).reindex(cats).fillna(0)
    return float(0.5 * np.abs(pa - pb).sum())


def _tvd_binned(a: pd.Series, b: pd.Series, bins: int = 20) -> float:
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    if hi <= lo:
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    pa, _ = np.histogram(a, bins=edges)
    pb, _ = np.histogram(b, bins=edges)
    pa = pa / max(pa.sum(), 1)
    pb = pb / max(pb.sum(), 1)
    return float(0.5 * np.abs(pa - pb).sum())


# ---------- pairwise association ----------

def _cramers_v(x: pd.Series, y: pd.Series) -> float:
    ct = pd.crosstab(x.astype(str), y.astype(str))
    n = ct.to_numpy().sum()
    if n == 0 or min(ct.shape) < 2:
        return 0.0
    expected = np.outer(ct.sum(axis=1), ct.sum(axis=0)) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum((ct.to_numpy() - expected) ** 2 / expected)
    k = min(ct.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else 0.0


def _corr_ratio(cat: pd.Series, num: pd.Series) -> float:
    df = pd.DataFrame({"c": cat.astype(str), "v": num.astype(float)}).dropna()
    if df.empty or df["v"].var() == 0:
        return 0.0
    means = df.groupby("c")["v"].mean()
    counts = df.groupby("c")["v"].count()
    ss_between = float((counts * (means - df["v"].mean()) ** 2).sum())
    ss_total = float(((df["v"] - df["v"].mean()) ** 2).sum())
    return float(np.sqrt(ss_between / ss_total)) if ss_total > 0 else 0.0


def association_matrix(
    df: pd.DataFrame, categorical: list[str], continuous: list[str]
) -> pd.DataFrame:
    cols = list(df.columns)
    M = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            a_cat, b_cat = a in categorical, b in categorical
            if a_cat and b_cat:
                v = _cramers_v(df[a], df[b])
            elif not a_cat and not b_cat:
                v = abs(df[[a, b]].astype(float).corr().iloc[0, 1])
                v = 0.0 if np.isnan(v) else v
            else:
                cat, num = (a, b) if a_cat else (b, a)
                v = _corr_ratio(df[cat], df[num])
            M.loc[a, b] = M.loc[b, a] = v
    return M


# ---------- distinguishability ----------

def detection_metrics(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    categorical: list[str],
    continuous: list[str],
    seed: int = 0,
    max_n: int = 20000,
) -> dict:
    rng = np.random.default_rng(seed)
    r = real.sample(min(len(real), max_n), random_state=seed)
    s = synth.sample(min(len(synth), max_n), random_state=seed)
    X = pd.concat([r, s], ignore_index=True)[categorical + continuous]
    y = np.r_[np.zeros(len(r)), np.ones(len(s))]
    perm = rng.permutation(len(y))
    X, y = X.iloc[perm].reset_index(drop=True), y[perm]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    logit = Pipeline(
        [
            ("pre", make_tabular_preprocessor(categorical, continuous)),
            ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
        ]
    )
    p = cross_val_predict(logit, X, y, cv=cv, method="predict_proba")[:, 1]
    c = y.mean()
    pmse = float(np.mean((p - c) ** 2))

    gbm = Pipeline(
        [
            ("pre", make_tabular_preprocessor(categorical, continuous)),
            ("clf", HistGradientBoostingClassifier(random_state=seed)),
        ]
    )
    p2 = cross_val_predict(gbm, X, y, cv=cv, method="predict_proba")[:, 1]
    return {"pmse": pmse, "detection_auc": float(roc_auc_score(y, p2))}


# ---------- entry point ----------

def fidelity_report(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    categorical: list[str],
    continuous: list[str],
    seed: int = 0,
) -> dict:
    tvds, wass = [], []
    for c in categorical:
        tvds.append(_tvd_categorical(real[c], synth[c]))
    for c in continuous:
        tvds.append(_tvd_binned(real[c].astype(float), synth[c].astype(float)))
        sd = float(real[c].astype(float).std() or 1.0)
        wass.append(
            wasserstein_distance(
                real[c].astype(float) / sd, synth[c].astype(float) / sd
            )
        )
    Mr = association_matrix(real, categorical, continuous)
    Ms = association_matrix(
        synth, categorical, continuous
    ).reindex(index=Mr.index, columns=Mr.columns).fillna(0)
    n = len(Mr)
    off = ~np.eye(n, dtype=bool)
    assoc_delta = float(np.abs(Mr.to_numpy() - Ms.to_numpy())[off].mean()) if n > 1 else 0.0

    out = {
        "tvd_mean": float(np.mean(tvds)),
        "tvd_max": float(np.max(tvds)),
        "wasserstein_mean": float(np.mean(wass)) if wass else float("nan"),
        "assoc_delta": assoc_delta,
    }
    out.update(detection_metrics(real, synth, categorical, continuous, seed))
    return out
