"""Robin Hood / Matthew via a PAIRED TEST-SET bootstrap (the corrected rule).

Why this replaces the seed-only bootstrap in ``aggregate.py``
-------------------------------------------------------------
The classification in ``aggregate.py`` bootstraps the gap over generator SEEDS
only. That interval shrinks as seeds are added but never sees the sampling
noise of the fixed test set, which is SHARED between the differentially private
cell and its epsilon=inf baseline and does not shrink with seeds. The design
power analysis showed that this produces false Matthew / Robin Hood labels in a
substantial share of null cells. The correct interval resamples the test
INDIVIDUALS themselves, jointly for the DP cell and its baseline, so that both
the generator variability (averaged over seeds) and the test-set variability
(with its correlation across the two sides) enter the interval.

Definition
----------
For a family and a finite epsilon, with per-seed score vectors on the fixed
test set for the DP cell and for the family's epsilon=inf baseline:

  for each bootstrap replicate b:
     draw one resample of test individuals, stratified by (group, outcome),
     used identically on both sides;
     gap_dp(b)   = mean over seeds of [AUROC_focal - AUROC_rest] on that resample
     gap_base(b) = same, computed from the baseline seeds on the SAME resample
     contrast(b) = |gap_dp(b)| - |gap_base(b)|

  Matthew    if the percentile interval of contrast lies entirely above 0,
  RobinHood  if entirely below 0,
  Neutral    otherwise.

Absolute gaps match the convention of ``aggregate.py`` (the disadvantage
magnitude). The stratified resample keeps each group's class counts fixed, so
the focal-positive count, which drives the whole analysis, does not fluctuate
between replicates.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


def _fast_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUROC. Returns nan if a class is absent."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(np.concatenate([neg, pos]), kind="mergesort")
    ranks = np.empty(order.size, dtype=float)
    ranks[order] = np.arange(1, order.size + 1)
    # average ranks for ties
    _assign_tie_ranks(np.concatenate([neg, pos]), ranks)
    r_pos = ranks[neg.size:].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def _assign_tie_ranks(values: np.ndarray, ranks: np.ndarray) -> None:
    order = np.argsort(values, kind="mergesort")
    sv = values[order]
    i = 0
    n = len(sv)
    while i < n:
        j = i
        while j + 1 < n and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1


def _gap(scores: np.ndarray, y: np.ndarray, focal: np.ndarray) -> float:
    a = _fast_auroc(scores[focal], y[focal])
    b = _fast_auroc(scores[~focal], y[~focal])
    return a - b


def _strata_indices(y: np.ndarray, focal: np.ndarray) -> list[np.ndarray]:
    idx = np.arange(len(y))
    out = []
    for g in (focal, ~focal):
        for c in (y == 1, y == 0):
            s = idx[g & c]
            if s.size:
                out.append(s)
    return out


def _load_family_scores(scores_dir: Path, dataset: str, family: str):
    """Return {epsilon_label: [score_vec per seed]} for one family."""
    pat = re.compile(
        rf"sweep__{re.escape(dataset)}__{re.escape(family)}__eps(.+?)__seed(\d+)\.npy$"
    )
    out: dict[str, list[np.ndarray]] = {}
    for p in scores_dir.glob(f"sweep__{dataset}__{family}__eps*.npy"):
        m = pat.search(p.name)
        if not m:
            continue
        out.setdefault(m.group(1), []).append(np.load(p))
    return out


def robin_hood_matthew_paired(
    output_dir: str | Path,
    dataset: str,
    families: list[str],
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    out = Path(output_dir)
    scores_dir = out / "scores"
    meta_path = scores_dir / "_test_meta.npz"
    if not meta_path.exists():
        raise FileNotFoundError(
            "scores/_test_meta.npz not found; re-run the sweep with the "
            "score-persisting run_sweep so per-individual scores exist."
        )
    meta = np.load(meta_path)
    y = meta["y_true"].astype(int)
    focal = meta["focal_mask"].astype(bool)
    strata = _strata_indices(y, focal)
    rng = np.random.default_rng(seed)

    rows = []
    for family in families:
        fam_scores = _load_family_scores(scores_dir, dataset, family)
        if "inf" not in fam_scores:
            continue
        base_seeds = fam_scores["inf"]
        for elabel, dp_seeds in fam_scores.items():
            if elabel == "inf":
                continue
            contrasts = np.empty(n_boot)
            for bi in range(n_boot):
                resampled = np.concatenate(
                    [s[rng.integers(0, s.size, s.size)] for s in strata]
                )
                ys, fs = y[resampled], focal[resampled]
                gdp = np.nanmean(
                    [abs(_gap(sv[resampled], ys, fs)) for sv in dp_seeds]
                )
                gbase = np.nanmean(
                    [abs(_gap(sv[resampled], ys, fs)) for sv in base_seeds]
                )
                contrasts[bi] = gdp - gbase
            lo, hi = np.nanpercentile(contrasts, [2.5, 97.5])
            mean = float(np.nanmean(contrasts))
            label = "Matthew" if lo > 0 else "RobinHood" if hi < 0 else "Neutral"
            rows.append({
                "dataset": dataset, "family": family,
                "epsilon": float("inf") if elabel == "inf" else float(elabel),
                "gap_metric": "fair_gap_auroc_paired",
                "delta_abs_gap_mean": mean,
                "delta_abs_gap_lo": float(lo), "delta_abs_gap_hi": float(hi),
                "n_seeds_dp": len(dp_seeds), "n_seeds_base": len(base_seeds),
                "n_boot": n_boot, "classification": label,
                "method": "paired_test_set_bootstrap",
            })
    if rows:
        df = pd.DataFrame(rows).sort_values(["family", "epsilon"])
    else:  # no family had an eps=inf score baseline
        df = pd.DataFrame(
            columns=["dataset", "family", "epsilon", "gap_metric",
                     "delta_abs_gap_mean", "delta_abs_gap_lo",
                     "delta_abs_gap_hi", "n_seeds_dp", "n_seeds_base",
                     "n_boot", "classification", "method"]
        )
    df.to_csv(out / "robin_hood_matthew_paired.csv", index=False)
    return df
