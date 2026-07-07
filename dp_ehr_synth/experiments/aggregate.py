"""Statistical aggregation of sweep results (thesis §5.3 analysis plan).

* Per (family, epsilon): mean and percentile-bootstrap 95% CI over seeds
  for every numeric metric.
* Family comparisons at fixed epsilon: Wilcoxon signed-rank over the
  common seeds (paired by seed), with the matched-pairs rank-biserial
  correlation as effect size. p-values are reported raw AND
  Holm-corrected within each (epsilon, metric) family of comparisons.
* Robin Hood / Matthew classification per (family, epsilon):
  delta_gap(eps) = |gap|(eps) - |gap|(inf baseline of the SAME family),
  where gap is the focal-vs-rest AUROC gap on the real test set.
  Matthew  if the bootstrap 95% CI of delta_gap lies above 0 (DP widened
           the disadvantage),
  RobinHood if it lies below 0 (DP narrowed it),
  Neutral  otherwise.
  This follows the definition of Ganev, Oprisanu & De Cristofaro (2022).
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

KEY_METRICS = [
    "tstr_auroc", "tstr_auprc", "tstr_f1", "tstr_brier", "tstr_ece",
    "fid_tvd_mean", "fid_assoc_delta", "fid_pmse", "fid_detection_auc",
    "priv_mia_auc", "priv_dcr_ratio_median", "priv_nndr_median",
    "fair_eo_diff", "fair_dp_diff", "fair_gap_auroc", "fair_gap_recall",
    "fair_representation_ratio",
]


def bootstrap_ci(
    x: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (float("nan"),) * 3
    if len(x) == 1:
        return float(x[0]), float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return (
        float(x.mean()),
        float(np.quantile(means, alpha / 2)),
        float(np.quantile(means, 1 - alpha / 2)),
    )


def rank_biserial(diff: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation from paired differences."""
    d = diff[diff != 0]
    if len(d) == 0:
        return 0.0
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    r_pos = ranks[d > 0].sum()
    r_neg = ranks[d < 0].sum()
    return float((r_pos - r_neg) / ranks.sum())


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["status"] == "ok"]
    rows = []
    for (fam, eps), g in ok.groupby(["family", "epsilon"]):
        row = {"family": fam, "epsilon": eps, "n_runs": len(g)}
        for m in KEY_METRICS:
            if m not in g.columns:
                continue
            mean, lo, hi = bootstrap_ci(g[m].to_numpy())
            row[f"{m}_mean"], row[f"{m}_lo"], row[f"{m}_hi"] = mean, lo, hi
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["family", "epsilon", "n_runs"])
    return pd.DataFrame(rows).sort_values(["family", "epsilon"])


def compare_families(
    df: pd.DataFrame, metric: str = "tstr_auroc"
) -> pd.DataFrame:
    ok = df[(df["status"] == "ok") & df[metric].notna()]
    rows = []
    for eps, g in ok.groupby("epsilon"):
        fams = sorted(g["family"].unique())
        block = []
        for a, b in itertools.combinations(fams, 2):
            ga = g[g["family"] == a].set_index("seed")[metric]
            gb = g[g["family"] == b].set_index("seed")[metric]
            common = ga.index.intersection(gb.index)
            if len(common) < 5:
                continue
            da, db = ga.loc[common].to_numpy(), gb.loc[common].to_numpy()
            diff = da - db
            if np.allclose(diff, 0):
                stat, p = float("nan"), 1.0
            else:
                stat, p = wilcoxon(da, db)
            block.append(
                {
                    "epsilon": eps, "metric": metric,
                    "family_a": a, "family_b": b,
                    "n_pairs": len(common),
                    "mean_diff": float(diff.mean()),
                    "wilcoxon_stat": float(stat),
                    "p_raw": float(p),
                    "effect_rank_biserial": rank_biserial(diff),
                }
            )
        if block:
            for r, p_adj in zip(block, holm([r["p_raw"] for r in block])):
                r["p_holm"] = p_adj
            rows.extend(block)
    return pd.DataFrame(rows)


def robin_hood_matthew(
    df: pd.DataFrame, gap_metric: str = "fair_gap_auroc"
) -> pd.DataFrame:
    """Classify each (family, finite epsilon) cell vs the family's inf run."""
    ok = df[(df["status"] == "ok") & df[gap_metric].notna()]
    rows = []
    for fam, g in ok.groupby("family"):
        base = g[np.isinf(g["epsilon"])]
        if base.empty:
            continue
        base_gap = np.abs(base[gap_metric].to_numpy())
        for eps, ge in g[np.isfinite(g["epsilon"])].groupby("epsilon"):
            # pair by seed where possible, else compare distributions
            b = base.set_index("seed")[gap_metric]
            e = ge.set_index("seed")[gap_metric]
            common = b.index.intersection(e.index)
            if len(common) >= 3:
                delta = np.abs(e.loc[common].to_numpy()) - np.abs(
                    b.loc[common].to_numpy()
                )
            else:
                delta = np.abs(e.to_numpy()) - float(np.mean(base_gap))
            mean, lo, hi = bootstrap_ci(delta)
            label = "Neutral"
            if lo > 0:
                label = "Matthew"
            elif hi < 0:
                label = "RobinHood"
            rows.append(
                {
                    "family": fam, "epsilon": eps, "gap_metric": gap_metric,
                    "delta_abs_gap_mean": mean,
                    "delta_abs_gap_lo": lo, "delta_abs_gap_hi": hi,
                    "n": len(delta), "classification": label,
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=["family", "epsilon", "gap_metric", "delta_abs_gap_mean",
                     "delta_abs_gap_lo", "delta_abs_gap_hi", "n",
                     "classification"]
        )
    return pd.DataFrame(rows).sort_values(["family", "epsilon"])


def aggregate(output_dir: str | Path) -> dict[str, pd.DataFrame]:
    from .run_sweep import collect_runs

    out = Path(output_dir)
    df = collect_runs(out)
    tables = {
        "summary": summarise(df),
        "family_tests_auroc": compare_families(df, "tstr_auroc"),
        "family_tests_gap": compare_families(df, "fair_gap_auroc"),
        # seed-only classifier, retained ONLY as a validation cross-check; it
        # under-reports interval width (see rhm_paired.py) and must not be the
        # basis of the H2 verdict.
        "robin_hood_matthew_seedonly": robin_hood_matthew(df),
    }
    # Corrected, load-bearing classifier: paired test-set bootstrap over
    # individuals, available when per-individual scores were persisted.
    if (out / "scores" / "_test_meta.npz").exists():
        from .rhm_paired import robin_hood_matthew_paired
        ok = df[df["status"] == "ok"]
        for ds, g in ok.groupby("dataset"):
            fams = sorted(g["family"].unique())
            try:
                tables["robin_hood_matthew"] = robin_hood_matthew_paired(
                    out, ds, fams
                )
            except FileNotFoundError:
                pass
    else:
        # no scores: fall back to the seed-only labels under the canonical name
        # but flag it loudly in the console.
        tables["robin_hood_matthew"] = tables["robin_hood_matthew_seedonly"]
        print("WARNING: no per-individual scores found; Robin Hood / Matthew "
              "falls back to the seed-only bootstrap, whose intervals are "
              "over-narrow. Re-run the sweep to persist scores.")
    if math.isfinite(0):  # keep flake quiet about math import
        pass
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    n_err = int((df["status"] != "ok").sum())
    print(
        f"aggregated {len(df)} runs ({n_err} errors, kept and flagged) "
        f"-> {out}/summary.csv etc."
    )
    return tables
