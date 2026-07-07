#!/usr/bin/env python3
"""
Design-stage power analysis for per-group AUROC gaps under DP synthetic data.

Purpose
-------
Before interpreting any Robin Hood / Matthew (RH/M) label, we need to know the
smallest fairness effect the experiment can actually resolve, given:

  (i)   the number of focal-group POSITIVES in the fixed test split
        (AUROC stability is driven by the minority class count, not rows),
  (ii)  the number of generator seeds per experimental cell,
  (iii) the classification rule (seed-level CI compared against the
        epsilon = infinity baseline gap).

This module simulates, under a stated generative model:

  1. the standard error of the DP-vs-baseline gap contrast,
  2. the minimum detectable effect (MDE) on the gap at given alpha and power,
  3. the false-label rate of the RH/M procedure under the null hypothesis
     (no true change in the gap relative to the baseline).

All numbers produced here are simulation outputs under stated assumptions.
They are design-stage quantities, not empirical results. The default counts
are order-of-magnitude placeholders taken from a back-of-envelope reading of
MIMIC-IV cohort characteristics; re-run with the actual test-split counts as
soon as the cohort exists (see --help).

Model
-----
Scores follow a binormal signal-detection model. Negatives of every group are
centred at 0; positives of group g under model m are centred at
mu_{g,m} = sqrt(2) * Phi^{-1}(AUROC_{g,m}). Each test individual carries a
latent trait u ~ N(0,1) that is SHARED across models; the score assigned by
model m to that individual is

    s = rho * u + sqrt(1 - rho^2) * e_m + mu_{g,m},      e_m ~ N(0,1) iid,

so rho controls how strongly the fixed test set couples the errors of the
baseline model and the DP models (rho = 0: independent rankings;
rho = 1: identical ranking noise, only the mus differ). This matters because
the RH/M rule builds its CI across generator seeds only, while the test-set
sampling noise is shared between the DP cells and the baseline; the shared
component does NOT enter the seed CI and can therefore produce false labels.

Generator-seed variability enters as per-seed jitter on the mus:
a shared component (whole model better/worse) with sd sigma_gen and a
group-specific component with sd sigma_gen_group. Only the group-specific
component moves the gap to first order.

Definitions
-----------
gap        = AUROC_reference - AUROC_focal        (positive: focal worse)
contrast   = mean_over_seeds(gap_DP) - gap_baseline
Matthew    : seed CI entirely above gap_baseline  (DP widened the gap)
Robin Hood : seed CI entirely below gap_baseline  (DP narrowed the gap)
Neutral    : otherwise
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

try:
    from scipy import stats as _sstats

    def _t_crit(dof: int, alpha: float) -> float:
        return float(_sstats.t.ppf(1.0 - alpha / 2.0, dof))

except ImportError:  # pragma: no cover
    _T05 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
            7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086,
            30: 2.042}

    def _t_crit(dof: int, alpha: float) -> float:
        if abs(alpha - 0.05) > 1e-9:
            return NormalDist().inv_cdf(1.0 - alpha / 2.0)
        keys = sorted(_T05)
        for k in keys:
            if dof <= k:
                return _T05[k]
        return 1.96


def mu_from_auroc(a: float) -> float:
    """Latent separation giving a target AUROC under the binormal model."""
    a = min(max(a, 0.501), 0.999)
    return math.sqrt(2.0) * NormalDist().inv_cdf(a)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUROC for continuous scores (ties have measure zero)."""
    neg_sorted = np.sort(neg)
    below = np.searchsorted(neg_sorted, pos, side="left")
    return float(below.mean()) / neg.size


@dataclass
class CellSpec:
    """One power-analysis cell. Counts refer to the FIXED TEST SPLIT."""
    n_focal_pos: int
    n_focal_neg: int
    n_ref_pos: int
    n_ref_neg: int
    base_auroc_focal: float = 0.83   # epsilon = infinity model
    base_auroc_ref: float = 0.85
    dp_auroc_ref: float = 0.80       # mean DP-model level, reference group
    dp_gap_shift: float = 0.0        # TRUE change in gap under DP (0 = null)
    n_seeds: int = 5
    sigma_gen: float = 0.05          # shared per-seed jitter, latent scale
    sigma_gen_group: float = 0.025   # group-specific per-seed jitter
    rho: float = 0.5                 # test-set coupling across models
    alpha: float = 0.05
    power: float = 0.80


def _group_scores(rng, u_pos, u_neg, mu, rho):
    r2 = math.sqrt(1.0 - rho * rho)
    s_pos = rho * u_pos + r2 * rng.standard_normal(u_pos.size) + mu
    s_neg = rho * u_neg + r2 * rng.standard_normal(u_neg.size)
    return s_pos, s_neg


def run_cell(spec: CellSpec, n_sims: int, rng: np.random.Generator) -> dict:
    """Simulate the full RH/M procedure n_sims times for one cell."""
    base_gap_true = spec.base_auroc_ref - spec.base_auroc_focal
    dp_auroc_focal = spec.dp_auroc_ref - (base_gap_true + spec.dp_gap_shift)

    mu_bf = mu_from_auroc(spec.base_auroc_focal)
    mu_br = mu_from_auroc(spec.base_auroc_ref)
    mu_df = mu_from_auroc(dp_auroc_focal)
    mu_dr = mu_from_auroc(spec.dp_auroc_ref)

    tcrit = _t_crit(spec.n_seeds - 1, spec.alpha)

    contrasts = np.empty(n_sims)
    labels = {"matthew": 0, "robin_hood": 0, "neutral": 0}
    ci_widths = np.empty(n_sims)

    for i in range(n_sims):
        # latent traits, shared across all models for this simulated test set
        u_fp = rng.standard_normal(spec.n_focal_pos)
        u_fn = rng.standard_normal(spec.n_focal_neg)
        u_rp = rng.standard_normal(spec.n_ref_pos)
        u_rn = rng.standard_normal(spec.n_ref_neg)

        # baseline (epsilon = infinity) model
        fp, fn = _group_scores(rng, u_fp, u_fn, mu_bf, spec.rho)
        rp, rn = _group_scores(rng, u_rp, u_rn, mu_br, spec.rho)
        gap_base = auroc(rp, rn) - auroc(fp, fn)

        # DP models, one per generator seed
        seed_gaps = np.empty(spec.n_seeds)
        for s in range(spec.n_seeds):
            j_shared = rng.normal(0.0, spec.sigma_gen)
            j_f = j_shared + rng.normal(0.0, spec.sigma_gen_group)
            j_r = j_shared + rng.normal(0.0, spec.sigma_gen_group)
            fp, fn = _group_scores(rng, u_fp, u_fn, mu_df + j_f, spec.rho)
            rp, rn = _group_scores(rng, u_rp, u_rn, mu_dr + j_r, spec.rho)
            seed_gaps[s] = auroc(rp, rn) - auroc(fp, fn)

        m = seed_gaps.mean()
        sd = seed_gaps.std(ddof=1)
        half = tcrit * sd / math.sqrt(spec.n_seeds)
        lo, hi = m - half, m + half
        ci_widths[i] = 2 * half
        contrasts[i] = m - gap_base

        if lo > gap_base:
            labels["matthew"] += 1
        elif hi < gap_base:
            labels["robin_hood"] += 1
        else:
            labels["neutral"] += 1

    se = float(contrasts.std(ddof=1))
    z = NormalDist().inv_cdf
    mde = (z(1.0 - spec.alpha / 2.0) + z(spec.power)) * se

    return {
        "n_focal_pos": spec.n_focal_pos,
        "n_seeds": spec.n_seeds,
        "dp_gap_shift": spec.dp_gap_shift,
        "se_contrast": se,
        "mde_gap": mde,
        "mean_contrast": float(contrasts.mean()),
        "median_ci_width": float(np.median(ci_widths)),
        "p_matthew": labels["matthew"] / n_sims,
        "p_robin_hood": labels["robin_hood"] / n_sims,
        "p_neutral": labels["neutral"] / n_sims,
    }


def stable_group(n_pos: int, n_neg: int, min_pos: int = 30,
                 min_neg: int = 30) -> bool:
    """Gate for per-group metric stability.

    Replaces the old min_group_n row-count gate: AUROC / recall stability is
    driven by the MINORITY CLASS count within the group, not the row count.
    Import this into the experiment runner.
    """
    return n_pos >= min_pos and n_neg >= min_neg


def demo(n_sims: int, seed: int, csv_path: str | None) -> None:
    rng = np.random.default_rng(seed)
    print(__doc__.split("Model")[0])
    print("DEMO GRID (placeholder counts; re-run with real cohort counts)")
    print("Assumed test split: prevalence 10 percent, focal share such that")
    print("focal positives take the values below; reference group scaled")
    print("accordingly. All cells simulated under the NULL (dp_gap_shift=0),")
    print("so p_matthew and p_robin_hood are FALSE-LABEL rates.\n")

    header = (f"{'focal_pos':>9} {'seeds':>5} {'SE(contrast)':>12} "
              f"{'MDE(gap)':>9} {'CI width':>9} {'%Matthew':>9} "
              f"{'%RobinHood':>10} {'%Neutral':>9}")
    print(header)
    print("-" * len(header))

    rows = []
    for nfp in (90, 180, 360):
        nfn = nfp * 9                      # prevalence 10 percent
        nrp = int(nfp * (0.88 / 0.12))     # focal share 12 percent
        nrn = nrp * 9
        for n_seeds in (2, 5, 10):
            spec = CellSpec(n_focal_pos=nfp, n_focal_neg=nfn,
                            n_ref_pos=nrp, n_ref_neg=nrn, n_seeds=n_seeds)
            r = run_cell(spec, n_sims, rng)
            rows.append(r)
            print(f"{nfp:>9d} {n_seeds:>5d} {r['se_contrast']:>12.4f} "
                  f"{r['mde_gap']:>9.4f} {r['median_ci_width']:>9.4f} "
                  f"{100*r['p_matthew']:>8.1f}% "
                  f"{100*r['p_robin_hood']:>9.1f}% "
                  f"{100*r['p_neutral']:>8.1f}%")

    if csv_path:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nWritten: {csv_path}")

    print("\nReading: MDE(gap) is the smallest true CHANGE in the AUROC gap")
    print("(DP versus baseline) detectable at alpha=0.05 with power 0.80.")
    print("If the effects reported in the literature are smaller than this,")
    print("the honest thesis claim is a bound, not a detection.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--n-focal-pos", type=int, default=None,
                   help="focal-group positives in the real test split")
    p.add_argument("--n-focal-neg", type=int, default=None)
    p.add_argument("--n-ref-pos", type=int, default=None)
    p.add_argument("--n-ref-neg", type=int, default=None)
    p.add_argument("--base-auroc-focal", type=float, default=0.83)
    p.add_argument("--base-auroc-ref", type=float, default=0.85)
    p.add_argument("--dp-auroc-ref", type=float, default=0.80)
    p.add_argument("--dp-gap-shift", type=float, default=0.0,
                   help="true change in gap under DP; 0 gives the null run")
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--sigma-gen", type=float, default=0.05)
    p.add_argument("--sigma-gen-group", type=float, default=0.025)
    p.add_argument("--rho", type=float, default=0.5)
    p.add_argument("--n-sims", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20260704)
    p.add_argument("--csv", type=str, default=None)
    args = p.parse_args(argv)

    have_counts = all(v is not None for v in (args.n_focal_pos,
                      args.n_focal_neg, args.n_ref_pos, args.n_ref_neg))
    if not have_counts:
        demo(min(args.n_sims, 400), args.seed, args.csv)
        return

    spec = CellSpec(args.n_focal_pos, args.n_focal_neg, args.n_ref_pos,
                    args.n_ref_neg, args.base_auroc_focal,
                    args.base_auroc_ref, args.dp_auroc_ref,
                    args.dp_gap_shift, args.n_seeds, args.sigma_gen,
                    args.sigma_gen_group, args.rho)
    r = run_cell(spec, args.n_sims, np.random.default_rng(args.seed))
    for k, v in r.items():
        print(f"{k:>16}: {v:.4f}" if isinstance(v, float) else f"{k:>16}: {v}")


if __name__ == "__main__":
    main()
