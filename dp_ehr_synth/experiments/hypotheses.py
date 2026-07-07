"""Hypothesis-level evidence for the thesis (H1-H4).

This module turns the aggregated sweep results into explicit, mechanical
verdicts for each hypothesis of Chapter 1, and into the figures that confirm
or refute them. Like ``plotting/figures.py`` it reads ONLY the result CSVs
produced by ``aggregate.py`` (and the mitigation runs), so a verdict can never
rest on a number the pipeline did not compute.

Inputs (all under the sweep output directory):
  summary.csv              family, epsilon, tstr_auroc_{mean,lo,hi},
                           fair_gap_auroc_{mean,lo,hi}, ...
  robin_hood_matthew.csv   family, epsilon, classification, delta_abs_gap_*
  mitigation.csv           dataset, family, epsilon, seed, strategy,
                           tstr_auroc, fair_gap_auroc, ...   (optional)

Outputs (under <out>/hypotheses/):
  hypotheses_verdicts.txt        one committed paragraph per hypothesis
  h3_separability_pairs.csv      every matched-utility / distinct-fairness pair
  fig_h1_utility_vs_eps.pdf      utility against the budget, per family
  fig_h2_gap_vs_eps.pdf          fairness gap against the budget, per family
  fig_h3_plane_<eps>.pdf         utility-fairness plane per budget, pairs joined
  fig_h3_pairs.pdf               gap intervals of the separability pairs
  fig_h4_mitigation.pdf          subgroup-aware vs global, gap and utility

Sign convention: the repo's ``fair_gap_auroc`` is AUROC(focal) - AUROC(rest),
so a more negative value means the focal group is worse served. Separability
only asks whether intervals overlap, so the convention does not affect it; the
figures state it in words.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# H4 acceptability margin, PRE-SPECIFIED (two AUROC points). Do not tune after
# the runs: a threshold chosen post hoc can always be chosen to flatter.
MAX_UTILITY_LOSS = 0.02

# Reference rows, not DP generators: excluded from generator-level claims
# (H1 monotonicity, H3 separability pairs, Pareto ranking). trtr is the
# non-private ceiling; dpsgd_direct is the directly-trained classifier of
# the thesis's §6.4 comparison, which releases a model, not synthetic data.
PSEUDO_FAMILIES = {"trtr", "dpsgd_direct"}

# Coarse family -> mechanism class, for the cross-class accounting caveat.
FAMILY_CLASS = {
    "mst": "marginal", "aim": "marginal", "privbayes": "marginal",
    "dpctgan": "gan", "patectgan": "gan", "dpgan": "gan",
    "dp_tvae": "vae", "tvae": "vae",
    "independent": "independent", "indep": "independent",
}
BLUE = "#4C6A92"; GREY = "#8A97A5"; DARK = "#33404E"; ACC = "#B0483C"; GREEN = "#4E7A4E"


def _cls(fam: str) -> str:
    return FAMILY_CLASS.get(str(fam).lower(), str(fam))


def _overlap(lo1, hi1, lo2, hi2) -> bool:
    return max(lo1, lo2) <= min(hi1, hi2)


# --------------------------------------------------------------------------- #
# H1: monotone privacy-utility trade-off
# --------------------------------------------------------------------------- #
def h1_monotonicity(summary: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    rows = []
    for fam, g in summary.groupby("family"):
        if fam in PSEUDO_FAMILIES:
            continue
        g = g[np.isfinite(g["epsilon"])].sort_values("epsilon")
        u = g["tstr_auroc_mean"].to_numpy()
        if len(u) < 2:
            continue
        diffs = np.diff(u)
        # allow ties; "monotone increasing in epsilon" means utility rises as
        # the budget loosens, within a small tolerance for bootstrap wiggle.
        monotone = bool(np.all(diffs >= -0.005))
        rows.append({"family": fam, "n_eps": len(u),
                     "monotone_increasing_in_eps": monotone,
                     "total_rise": float(u[-1] - u[0])})
    tab = pd.DataFrame(rows)
    n_ok = int(tab["monotone_increasing_in_eps"].sum()) if len(tab) else 0
    verdict = (
        f"H1 (monotone trade-off): {n_ok}/{len(tab)} families show utility "
        "rising monotonically as the budget loosens (tolerance 0.005 AUROC). "
        + ("Consistent with H1." if len(tab) and n_ok == len(tab)
           else "Departures are listed in the table and read case by case.")
    )
    return verdict, tab


# --------------------------------------------------------------------------- #
# H2: disparate degradation (uses the Robin Hood / Matthew table)
# --------------------------------------------------------------------------- #
def h2_verdict(rhm: pd.DataFrame,
               primary_family: str = "aim",
               primary_eps: float = 1.0) -> str:
    if rhm is None or rhm.empty:
        return "H2: no Robin Hood / Matthew table available."
    paired = ("method" in rhm.columns
              and (rhm["method"] == "paired_test_set_bootstrap").any())
    caveat = ("" if paired else
              " NOTE: this uses the seed-only bootstrap, whose interval is "
              "over-narrow; re-run with persisted scores so the paired "
              "test-set classifier can carry the confirmatory verdict.")
    cell = rhm[(rhm["family"].str.lower() == primary_family)
               & (np.isclose(rhm["epsilon"], primary_eps))]
    if cell.empty:
        counts = rhm["classification"].value_counts().to_dict()
        return (f"H2 (disparate degradation): primary cell "
                f"({primary_family}, eps={primary_eps}) absent; grid-wide "
                f"labels {counts}. Read the primary cell once it is present."
                + caveat)
    label = cell.iloc[0]["classification"]
    reading = {"Matthew": "widening consistent with the predicted direction",
               "RobinHood": "narrowing, contrary to the predicted direction",
               "Neutral": "no change resolvable at this cell's power"}.get(
                   label, label)
    return (f"H2 (disparate degradation): the pre-registered primary cell "
            f"({primary_family}, eps={primary_eps}) is classified {label}, "
            f"a {reading}. This is the single confirmatory test; every other "
            "cell is exploratory." + caveat)


# --------------------------------------------------------------------------- #
# H3: separability (matched utility, distinct fairness)
# --------------------------------------------------------------------------- #
def find_separability_pairs(summary: pd.DataFrame) -> pd.DataFrame:
    need = ["family", "epsilon", "tstr_auroc_mean", "tstr_auroc_lo",
            "tstr_auroc_hi", "fair_gap_auroc_mean", "fair_gap_auroc_lo",
            "fair_gap_auroc_hi"]
    missing = [c for c in need if c not in summary.columns]
    if missing:
        raise ValueError(f"summary.csv missing columns: {missing}")
    df = summary[~summary["family"].isin(PSEUDO_FAMILIES)]
    rows = []
    for eps, g in df.groupby("epsilon"):
        for a, b in itertools.combinations(g.itertuples(index=False), 2):
            matched_u = _overlap(a.tstr_auroc_lo, a.tstr_auroc_hi,
                                 b.tstr_auroc_lo, b.tstr_auroc_hi)
            distinct_gap = not _overlap(a.fair_gap_auroc_lo, a.fair_gap_auroc_hi,
                                        b.fair_gap_auroc_lo, b.fair_gap_auroc_hi)
            if matched_u and distinct_gap:
                rows.append({
                    "epsilon": eps, "family_A": a.family, "family_B": b.family,
                    "class_A": _cls(a.family), "class_B": _cls(b.family),
                    "cross_class": _cls(a.family) != _cls(b.family),
                    "utility_A": a.tstr_auroc_mean, "utility_B": b.tstr_auroc_mean,
                    "gap_A": a.fair_gap_auroc_mean, "gap_B": b.fair_gap_auroc_mean,
                    "gap_A_lo": a.fair_gap_auroc_lo, "gap_A_hi": a.fair_gap_auroc_hi,
                    "gap_B_lo": b.fair_gap_auroc_lo, "gap_B_hi": b.fair_gap_auroc_hi,
                })
    return pd.DataFrame(rows)


def h3_verdict(pairs: pd.DataFrame, n_cells: int) -> str:
    if len(pairs):
        within = int((~pairs["cross_class"]).sum())
        return (f"H3 (separability, the trilemma proper): SUPPORTED. "
                f"{len(pairs)} separability pair(s) among {n_cells} cells, of "
                f"which {within} lie within a single mechanism class and so do "
                "not depend on the nominal-epsilon caveat. At matched privacy "
                "and indistinguishable overall utility, the fairness gap "
                "differs beyond its intervals: fairness is a third axis, not a "
                "passenger of the other two.")
    return (f"H3 (separability): NOT SUPPORTED on this grid. No pair among "
            f"{n_cells} cells combines overlapping utility intervals with "
            "non-overlapping gap intervals, so the gap tracks utility wherever "
            "it moves. The pre-written fallback of Chapter 1 applies: fairness "
            "is reported as a measurable, neglected axis rather than a "
            "demonstrated trilemma.")


# --------------------------------------------------------------------------- #
# H4: mitigation acceptability (subgroup-aware 'conditional' vs baseline)
# --------------------------------------------------------------------------- #
def h4_verdict(mitig: pd.DataFrame | None,
               eps: float = 1.0,
               max_loss: float = MAX_UTILITY_LOSS) -> tuple[str, pd.DataFrame]:
    if mitig is None or mitig.empty:
        return ("H4 (mitigation): no mitigation results present; run "
                "run_mitigation.py (the 'conditional' strategy is the "
                "subgroup-aware, parallel-composition generator).",
                pd.DataFrame())
    # Failed cells are recorded as status=error rows with NaN metrics; they
    # must not enter the paired seed sets (a single NaN would propagate to
    # the bootstrap interval and silently force "not_supported").
    if "status" in mitig.columns:
        mitig = mitig[mitig["status"] == "ok"]
    m = mitig[np.isclose(mitig["epsilon"], eps)]
    rows = []
    for fam, g in m.groupby("family"):
        base = g[g["strategy"] == "baseline"]
        aware = g[g["strategy"] == "conditional"]
        if base.empty or aware.empty:
            continue
        # paired over seeds
        bj = base.set_index("seed"); aj = aware.set_index("seed")
        common = bj.index.intersection(aj.index)
        if len(common) < 3:
            continue
        d_gap = (np.abs(aj.loc[common, "fair_gap_auroc"].to_numpy())
                 - np.abs(bj.loc[common, "fair_gap_auroc"].to_numpy()))
        rng = np.random.default_rng(0)
        boot = rng.choice(d_gap, size=(2000, len(d_gap)), replace=True).mean(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        loss = float(bj.loc[common, "tstr_auroc"].mean()
                     - aj.loc[common, "tstr_auroc"].mean())
        narrowed = hi < 0
        verdict = ("supported" if (narrowed and loss <= max_loss)
                   else "narrowed_but_costly" if narrowed
                   else "not_supported")
        rows.append({"family": fam, "epsilon": eps,
                     "d_abs_gap_mean": float(d_gap.mean()),
                     "d_abs_gap_lo": float(lo), "d_abs_gap_hi": float(hi),
                     "utility_loss": loss, "verdict": verdict})
    tab = pd.DataFrame(rows)
    if tab.empty:
        return ("H4 (mitigation): mitigation runs present but no baseline vs "
                "conditional pair with >=3 shared seeds at this budget.", tab)
    ok = tab[tab["verdict"] == "supported"]["family"].tolist()
    txt = (f"H4 (mitigation): at eps={eps}, subgroup-aware generation is "
           f"acceptable (gap narrowed, utility loss <= {max_loss}) for "
           f"{len(ok)}/{len(tab)} families"
           + (f" ({', '.join(ok)})." if ok else ".")
           + " Verdicts per family are tabulated; the margin was fixed before "
           "the runs.")
    return txt, tab


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _plane(summary, pairs, eps, path, demo=False):
    g = summary[(summary["epsilon"] == eps)
                & ~summary["family"].isin(PSEUDO_FAMILIES)]
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for r in g.itertuples(index=False):
        ax.errorbar(r.tstr_auroc_mean, r.fair_gap_auroc_mean,
                    xerr=[[r.tstr_auroc_mean - r.tstr_auroc_lo],
                          [r.tstr_auroc_hi - r.tstr_auroc_mean]],
                    yerr=[[r.fair_gap_auroc_mean - r.fair_gap_auroc_lo],
                          [r.fair_gap_auroc_hi - r.fair_gap_auroc_mean]],
                    fmt="o", ms=5, lw=1.1, capsize=2.5, color=BLUE, ecolor=GREY)
        ax.annotate(r.family, (r.tstr_auroc_mean, r.fair_gap_auroc_mean),
                    textcoords="offset points", xytext=(6, 5), fontsize=7.5,
                    color=DARK)
    have_pairs = len(pairs) and "epsilon" in getattr(pairs, "columns", [])
    at_eps = pairs[pairs.epsilon == eps].itertuples(index=False) if have_pairs else []
    for p in at_eps:
        a = g[g.family == p.family_A].iloc[0]; b = g[g.family == p.family_B].iloc[0]
        ax.plot([a.tstr_auroc_mean, b.tstr_auroc_mean],
                [a.fair_gap_auroc_mean, b.fair_gap_auroc_mean],
                ls="--", lw=1.4, color=ACC, zorder=0)
    title = f"$\\varepsilon$ = {eps}: matched utility, distinct fairness = separability"
    if demo:
        title = "DEMO (toy data, pipeline check)\n" + title
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel("overall TSTR AUROC (matched-utility axis)")
    ax.set_ylabel("focal$-$rest AUROC gap")
    ax.grid(color="#e5e5e5", lw=0.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def _pairs_fig(pairs, path, demo=False):
    if not len(pairs):
        return
    fig, ax = plt.subplots(figsize=(6.6, 1.1 + 0.8 * len(pairs)))
    for i, p in enumerate(pairs.itertuples(index=False)):
        y = len(pairs) - i
        ax.plot([p.gap_A_lo, p.gap_A_hi], [y + 0.12] * 2, color=BLUE, lw=3,
                solid_capstyle="round")
        ax.plot([p.gap_B_lo, p.gap_B_hi], [y - 0.12] * 2, color=ACC, lw=3,
                solid_capstyle="round")
        tag = "*" if p.cross_class else ""
        ax.text(min(p.gap_A_lo, p.gap_B_lo) - 0.004, y,
                f"$\\varepsilon$={p.epsilon}: {p.family_A} vs {p.family_B}{tag}",
                ha="right", va="center", fontsize=7.4, color=DARK)
    ax.set_yticks([])
    ax.set_xlabel("focal$-$rest AUROC gap (interval per configuration; "
                  "* = cross-class, nominal-eps caveat)")
    t = "H3 separability pairs"
    ax.set_title(("DEMO (toy data)\n" if demo else "") + t, fontsize=9)
    ax.grid(axis="x", color="#e5e5e5", lw=0.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def _metric_fig(summary, metric, ylabel, path, demo=False):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for fam, g in summary.groupby("family"):
        if fam == "trtr":
            continue
        g = g[np.isfinite(g["epsilon"])].sort_values("epsilon")
        if not len(g):
            continue
        ax.plot(g["epsilon"], g[f"{metric}_mean"], marker="o", label=fam)
        ax.fill_between(g["epsilon"], g[f"{metric}_lo"], g[f"{metric}_hi"],
                        alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel("privacy budget $\\varepsilon$ (log scale)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7.5); ax.grid(color="#e5e5e5", lw=0.5)
    if demo:
        ax.set_title("DEMO (toy data)", fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run(output_dir: str | Path, demo: bool = False) -> dict:
    out = Path(output_dir)
    hyp = out / "hypotheses"
    hyp.mkdir(parents=True, exist_ok=True)

    def _read_csv(path: Path):
        if not path.exists():
            return None
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:  # e.g. mitigation.csv with 0 rows
            return None

    summary = pd.read_csv(out / "summary.csv")
    rhm = _read_csv(out / "robin_hood_matthew.csv")
    mitig = _read_csv(out / "mitigation.csv")

    v1, t1 = h1_monotonicity(summary)
    v2 = h2_verdict(rhm)
    pairs = find_separability_pairs(summary)
    n_cells = int((~summary["family"].isin(PSEUDO_FAMILIES)).sum())
    v3 = h3_verdict(pairs, n_cells)
    # One H4 verdict per mitigation budget actually run (default grid: 1, 4).
    if mitig is not None and not mitig.empty:
        mit_eps = sorted(e for e in mitig["epsilon"].unique() if np.isfinite(e))
    else:
        mit_eps = [1.0]
    v4_parts, t4_parts = [], []
    for me in mit_eps:
        v, t = h4_verdict(mitig, eps=float(me))
        v4_parts.append(v)
        if len(t):
            t4_parts.append(t)
    v4 = "\n\n".join(v4_parts)
    t4 = pd.concat(t4_parts, ignore_index=True) if t4_parts else pd.DataFrame()

    pairs.to_csv(hyp / "h3_separability_pairs.csv", index=False)
    t1.to_csv(hyp / "h1_monotonicity.csv", index=False)
    if len(t4):
        t4.to_csv(hyp / "h4_mitigation.csv", index=False)
    (hyp / "hypotheses_verdicts.txt").write_text(
        "\n\n".join([v1, v2, v3, v4]) + "\n")

    _metric_fig(summary, "tstr_auroc", "overall TSTR AUROC",
                hyp / "fig_h1_utility_vs_eps.pdf", demo)
    _metric_fig(summary, "fair_gap_auroc", "focal$-$rest AUROC gap",
                hyp / "fig_h2_gap_vs_eps.pdf", demo)
    for eps in sorted(e for e in summary["epsilon"].unique() if np.isfinite(e)):
        _plane(summary, pairs, eps, hyp / f"fig_h3_plane_eps{eps}.pdf", demo)
    _pairs_fig(pairs, hyp / "fig_h3_pairs.pdf", demo)

    print(v1); print(v2); print(v3); print(v4)
    print(f"\nwritten -> {hyp}/")
    return {"h1": v1, "h2": v2, "h3": v3, "h4": v4,
            "separability_pairs": pairs}
