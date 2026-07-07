"""Which differentially private generator is best across the three axes?

Privacy is the axis held fixed: at a given budget epsilon every generator
carries the same nominal (epsilon, delta), so a generator is "better" at that
budget when it delivers more downstream utility AND a smaller majority-minority
gap. That makes the choice a two-objective problem at each epsilon (maximise
utility, minimise the disadvantage magnitude), and the honest way to answer it
is a Pareto analysis that respects the confidence intervals, not a single
hand-weighted score.

This module reads the aggregated ``summary.csv`` and produces:

* ``pareto_by_epsilon.csv``  -- for each epsilon, whether each generator is on
  the interval-Pareto frontier (no other generator is at least as good on both
  axes with a strictly non-overlapping interval on at least one);
* ``ranking.csv``            -- generators ordered by how often they are
  Pareto-optimal across the sweep, with a transparent composite as a tie-break;
* ``best_model.txt``         -- a defensible recommendation, stated with its
  caveats (nominal-epsilon comparability, the budget at which it holds);
* ``fig_frontier_eps<...>.pdf`` -- the utility-fairness frontier per epsilon,
  Pareto set highlighted.

Interval dominance: A dominates B at a fixed epsilon when A is not worse than B
on either axis and strictly better (non-overlapping intervals) on at least one.
"Not worse" uses interval overlap so that dominance is never claimed on noise.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FAMILY_CLASS = {
    "mst": "marginal", "aim": "marginal", "privbayes": "marginal",
    "dpctgan": "gan", "patectgan": "gan", "dpgan": "gan",
    "dp_tvae": "vae", "tvae": "vae",
    "independent": "independent", "indep": "independent",
}
# Reference rows, not DP generators: never ranked. trtr has no privacy at
# all; dpsgd_direct releases a classifier, not synthetic data, so "best
# generator" must not be allowed to name it.
PSEUDO_FAMILIES = {"trtr", "dpsgd_direct"}
BLUE = "#4C6A92"; ACC = "#B0483C"; GREY = "#8A97A5"; DARK = "#33404E"; GREEN = "#4E7A4E"


def _cls(f):
    return FAMILY_CLASS.get(str(f).lower(), str(f))


def _better_util(a, b):
    """A strictly better utility than B (higher AUROC, non-overlapping)."""
    return a.tstr_auroc_lo > b.tstr_auroc_hi


def _worse_util(a, b):
    return b.tstr_auroc_lo > a.tstr_auroc_hi


def _abs_gap_interval(row):
    """Interval for the disadvantage magnitude |gap|. If the signed gap
    interval straddles zero, the magnitude floor is 0."""
    lo, hi = row.fair_gap_auroc_lo, row.fair_gap_auroc_hi
    if lo <= 0 <= hi:
        return 0.0, max(abs(lo), abs(hi))
    m = min(abs(lo), abs(hi))
    M = max(abs(lo), abs(hi))
    return m, M


def _better_fair(a, b):
    """A strictly fairer than B (smaller |gap|, non-overlapping intervals)."""
    _, a_hi = _abs_gap_interval(a)
    b_lo, _ = _abs_gap_interval(b)
    return a_hi < b_lo


def _worse_fair(a, b):
    _, b_hi = _abs_gap_interval(b)
    a_lo, _ = _abs_gap_interval(a)
    return b_hi < a_lo


def _dominates(a, b):
    not_worse = not _worse_util(a, b) and not _worse_fair(a, b)
    strictly = _better_util(a, b) or _better_fair(a, b)
    return not_worse and strictly


def pareto_by_epsilon(summary: pd.DataFrame) -> pd.DataFrame:
    df = summary[~summary["family"].isin(PSEUDO_FAMILIES)
                 & np.isfinite(summary["epsilon"])]
    # Interval comparisons with NaN endpoints are always False, which would
    # make a NaN-interval row silently undominatable; rank only resolvable rows.
    have = (df["tstr_auroc_lo"].notna() & df["tstr_auroc_hi"].notna()
            & df["fair_gap_auroc_lo"].notna() & df["fair_gap_auroc_hi"].notna())
    if (~have).any():
        dropped = df.loc[~have, ["family", "epsilon"]].to_records(index=False)
        print(f"[ranking] NOTE: {len(dropped)} cell(s) lack finite intervals "
              f"and are excluded from the Pareto analysis: {list(dropped)}")
    df = df[have]
    rows = []
    for eps, g in df.groupby("epsilon"):
        recs = list(g.itertuples(index=False))
        for a in recs:
            dominated_by = [b.family for b in recs
                            if b.family != a.family and _dominates(b, a)]
            rows.append({
                "epsilon": eps, "family": a.family, "class": _cls(a.family),
                "tstr_auroc": a.tstr_auroc_mean,
                "abs_gap": abs(a.fair_gap_auroc_mean),
                "pareto_optimal": len(dominated_by) == 0,
                "dominated_by": ";".join(dominated_by),
            })
    return pd.DataFrame(rows)


def _composite(summary: pd.DataFrame, w_util=0.5, w_fair=0.5) -> pd.DataFrame:
    """Transparent tie-break only: within each epsilon, min-max normalise
    utility (higher better) and |gap| (lower better) to [0,1], average with
    stated weights. Reported alongside the Pareto count, never instead of it."""
    df = summary[~summary["family"].isin(PSEUDO_FAMILIES)
                 & np.isfinite(summary["epsilon"])].copy()
    df["abs_gap"] = df["fair_gap_auroc_mean"].abs()
    parts = []
    for eps, g in df.groupby("epsilon"):
        u = g["tstr_auroc_mean"]
        gap = g["abs_gap"]
        un = (u - u.min()) / (u.max() - u.min()) if u.max() > u.min() else u * 0 + 0.5
        fn = (gap.max() - gap) / (gap.max() - gap.min()) if gap.max() > gap.min() else gap * 0 + 0.5
        gg = g.copy()
        gg["composite"] = w_util * un + w_fair * fn
        parts.append(gg)
    return pd.concat(parts)


def rank(summary: pd.DataFrame, primary_eps: float = 1.0) -> pd.DataFrame:
    par = pareto_by_epsilon(summary)
    comp = _composite(summary)
    n_eps = par["epsilon"].nunique()
    rows = []
    for fam, g in par.groupby("family"):
        c = comp[comp["family"] == fam]
        prim = c[np.isclose(c["epsilon"], primary_eps)]
        rows.append({
            "family": fam, "class": _cls(fam),
            "pareto_optimal_count": int(g["pareto_optimal"].sum()),
            "pareto_optimal_frac": float(g["pareto_optimal"].mean()),
            "mean_composite": float(c["composite"].mean()),
            "composite_at_primary_eps": (float(prim["composite"].iloc[0])
                                         if len(prim) else float("nan")),
        })
    out = pd.DataFrame(rows).sort_values(
        ["pareto_optimal_count", "mean_composite"], ascending=False
    ).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def best_model_statement(ranking: pd.DataFrame, par: pd.DataFrame,
                         primary_eps: float = 1.0) -> str:
    if ranking.empty:
        return "No finite-epsilon rows to rank."
    top = ranking.iloc[0]
    prim = par[np.isclose(par["epsilon"], primary_eps)]
    prim_opt = prim[prim["pareto_optimal"]]["family"].tolist()
    cross = ("Comparisons across mechanism CLASSES are at matched nominal "
             "epsilon and inherit the accounting caveat; comparisons within a "
             "class do not.")
    lead = (
        f"Best generator across the three axes: {top['family']} "
        f"({top['class']} class). It is Pareto-optimal at "
        f"{top['pareto_optimal_count']}/{par['epsilon'].nunique()} budgets, the "
        f"most of any generator, meaning at those budgets no rival delivers both "
        f"higher utility and a smaller majority-minority gap once the intervals "
        f"are respected."
    )
    at_prim = (
        f" At the pre-registered primary budget epsilon={primary_eps}, the "
        f"Pareto-optimal generators are: {', '.join(prim_opt) if prim_opt else 'none resolved'}."
    )
    caveat = (
        " This ranking holds utility and fairness against a FIXED privacy "
        "budget; it does not claim one generator is more private than another. "
        + cross
    )
    return lead + at_prim + caveat


def _frontier_fig(summary, par, eps, path):
    g = summary[~summary["family"].isin(PSEUDO_FAMILIES)
                & (summary["epsilon"] == eps)]
    pe = par[par["epsilon"] == eps].set_index("family")
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for r in g.itertuples(index=False):
        opt = bool(pe.loc[r.family, "pareto_optimal"]) if r.family in pe.index else False
        ax.errorbar(
            r.tstr_auroc_mean, abs(r.fair_gap_auroc_mean),
            xerr=[[r.tstr_auroc_mean - r.tstr_auroc_lo],
                  [r.tstr_auroc_hi - r.tstr_auroc_mean]],
            fmt="o", ms=7 if opt else 5,
            color=ACC if opt else GREY,
            ecolor=GREY, lw=1.1, capsize=2.5, zorder=3 if opt else 2)
        ax.annotate(r.family + ("  (frontier)" if opt else ""),
                    (r.tstr_auroc_mean, abs(r.fair_gap_auroc_mean)),
                    textcoords="offset points", xytext=(6, 4),
                    fontsize=7.5, color=DARK)
    ax.set_xlabel("overall TSTR AUROC  (higher is better $\\rightarrow$)")
    ax.set_ylabel("|majority$-$minority gap|  ($\\leftarrow$ lower is fairer)")
    ax.invert_yaxis()  # fairer (smaller gap) toward the top
    ax.set_title(f"$\\varepsilon$ = {eps}: best generators are top-right "
                 "(fair and useful)", fontsize=8.5)
    ax.grid(color="#e5e5e5", lw=0.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def run(output_dir: str | Path, primary_eps: float = 1.0) -> dict:
    out = Path(output_dir)
    rank_dir = out / "ranking"
    rank_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(out / "summary.csv")

    par = pareto_by_epsilon(summary)
    ranking = rank(summary, primary_eps)
    statement = best_model_statement(ranking, par, primary_eps)

    par.to_csv(rank_dir / "pareto_by_epsilon.csv", index=False)
    ranking.to_csv(rank_dir / "ranking.csv", index=False)
    (rank_dir / "best_model.txt").write_text(statement + "\n")
    for eps in sorted(par["epsilon"].unique()):
        _frontier_fig(summary, par, eps, rank_dir / f"fig_frontier_eps{eps}.pdf")

    print(statement)
    print(f"\nRanking:\n{ranking.to_string(index=False)}")
    print(f"\nwritten -> {rank_dir}/")
    return {"ranking": ranking, "pareto": par, "statement": statement}
