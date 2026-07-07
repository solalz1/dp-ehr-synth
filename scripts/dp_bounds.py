#!/usr/bin/env python3
"""
Differentially private column bounds via the exponential mechanism for
quantiles (Smith, 2011).

Why this exists
---------------
The independent baseline previously treated per-column min/max as public.
Min and max are maximally sensitive statistics: a single outlier moves them
arbitrarily, so releasing them is effectively an infinite-epsilon step bolted
onto an epsilon-DP mechanism. This module replaces that shortcut with private
quantile estimates, so the independent baseline becomes END-TO-END
(epsilon, 0)-DP, conditional only on a schema-level OUTER range.

The outer range [lower, upper] passed to these functions must be
schema-level knowledge (for example, physiologically possible ranges for a
lab value, or the documented coding range of a categorical-ordinal field),
never derived from the data. This residual assumption is far weaker than
data-derived min/max and must be stated in the accounting string.

Mechanism
---------
For a quantile q on n clamped points, candidate outputs are the n+1 intervals
between consecutive order statistics (with the outer range as end caps). The
utility of any y in interval i is u(y) = -| i - q*n |, where i is the number
of data points strictly below y. Adding or removing one record changes u by
at most 1, so the exponential mechanism with weight
    length(interval_i) * exp(epsilon * u_i / 2)
is epsilon-DP. We then draw uniformly within the selected interval.

Composition: estimating both a lower and an upper bound spends the given
epsilon_total additively (epsilon_total / 2 each, pure DP; equivalently
account in zCDP with rho = epsilon^2 / 8 per query if the rest of the
pipeline uses zCDP).
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

import numpy as np


def exponential_mechanism_quantile(x, q: float, epsilon: float,
                                   lower: float, upper: float,
                                   rng: np.random.Generator) -> float:
    """Return an epsilon-DP estimate of the q-quantile of x.

    x is clamped to the schema-level outer range [lower, upper] before use;
    the clamping is part of the mechanism and does not consume budget.
    """
    if not (0.0 < q < 1.0):
        raise ValueError("q must be in (0, 1)")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if not lower < upper:
        raise ValueError("need lower < upper")

    x = np.clip(np.asarray(x, dtype=float), lower, upper)
    n = x.size
    if n == 0:
        return float(rng.uniform(lower, upper))

    xs = np.sort(x)
    edges = np.concatenate(([lower], xs, [upper]))
    lengths = np.diff(edges)                      # n + 1 intervals
    ranks = np.arange(n + 1, dtype=float)         # points strictly below
    utilities = -np.abs(ranks - q * n)            # sensitivity 1

    with np.errstate(divide="ignore"):
        logw = np.log(lengths) + epsilon * utilities / 2.0
    logw[lengths <= 0] = -np.inf
    logw -= logw.max()
    w = np.exp(logw)
    w /= w.sum()

    i = rng.choice(n + 1, p=w)
    return float(rng.uniform(edges[i], edges[i + 1]))


@dataclass
class PrivateBounds:
    lower: float
    upper: float
    meta: dict = field(default_factory=dict)


def private_bounds(x, epsilon_total: float, outer_lower: float,
                   outer_upper: float, q_low: float = 0.005,
                   q_high: float = 0.995, log_space: bool = False,
                   rng: np.random.Generator | None = None) -> PrivateBounds:
    """Estimate (q_low, q_high) quantiles privately and return them as
    clipping bounds for downstream preprocessing.

    Spends epsilon_total (pure DP, additive composition over two queries).

    log_space: for heavy-tailed non-negative columns, run the mechanism on
    log1p-transformed values (with the outer range transformed the same
    way). The transform is data-independent and inverted afterwards, so it
    is free post-processing under DP, and it stops the empty upper tail of
    a loose outer range from dominating the exponential weights.

    Failure mode: if the two draws cross (possible at very small epsilon),
    we fall back to the schema-level outer range and record that in meta,
    which is honest and still end-to-end DP.
    """
    rng = rng or np.random.default_rng()
    eps_each = epsilon_total / 2.0

    if log_space:
        if outer_lower < 0:
            raise ValueError("log_space requires a non-negative outer range")
        xt = np.log1p(np.asarray(x, dtype=float))
        lo_t, hi_t = math.log1p(outer_lower), math.log1p(outer_upper)
        lo = math.expm1(exponential_mechanism_quantile(
            xt, q_low, eps_each, lo_t, hi_t, rng))
        hi = math.expm1(exponential_mechanism_quantile(
            xt, q_high, eps_each, lo_t, hi_t, rng))
    else:
        lo = exponential_mechanism_quantile(x, q_low, eps_each,
                                            outer_lower, outer_upper, rng)
        hi = exponential_mechanism_quantile(x, q_high, eps_each,
                                            outer_lower, outer_upper, rng)
    fell_back = False
    if not lo < hi:
        lo, hi = outer_lower, outer_upper
        fell_back = True
    meta = {
        "mechanism": "exponential_mechanism_quantile (Smith 2011)",
        "epsilon_spent": epsilon_total,
        "zcdp_rho_equivalent": 2 * (eps_each ** 2) / 8.0,
        "q_low": q_low,
        "q_high": q_high,
        "outer_range_assumption": "schema-level, not data-derived",
        "log_space": log_space,
        "fallback_to_outer_range": fell_back,
    }
    return PrivateBounds(lo, hi, meta)


def demo(seed: int = 20260704) -> None:
    rng = np.random.default_rng(seed)
    n = 20000
    # heavy-tailed synthetic column (for example a length-of-stay-like value)
    x = np.exp(rng.normal(3.0, 0.8, size=n))
    outer = (0.0, 5000.0)  # schema-level plausible range, deliberately loose
    tq_lo, tq_hi = np.quantile(x, [0.005, 0.995])

    print("DP bounds demo: lognormal column, n = 20000,")
    print(f"true 0.5 / 99.5 percent quantiles: {tq_lo:.1f} / {tq_hi:.1f}")
    print(f"schema outer range: {outer}\n")
    print(f"{'eps_total':>9} {'space':>6} {'|err lower|':>12} "
          f"{'|err upper|':>12} {'fallbacks':>9}   (mean over 200 reps)")

    for eps in (0.05, 0.1, 0.5, 1.0):
        for log_space in (False, True):
            errs_lo, errs_hi, fb = [], [], 0
            for _ in range(200):
                b = private_bounds(x, eps, *outer, log_space=log_space,
                                   rng=rng)
                if b.meta["fallback_to_outer_range"]:
                    fb += 1
                    continue
                errs_lo.append(abs(b.lower - tq_lo))
                errs_hi.append(abs(b.upper - tq_hi))
            tag = "log" if log_space else "linear"
            print(f"{eps:>9.2f} {tag:>6} {np.mean(errs_lo):>12.2f} "
                  f"{np.mean(errs_hi):>12.2f} {fb:>9d}")

    print("\nReading: with a deliberately loose outer range, tight bounds")
    print("need roughly eps_total >= 0.5 per column; below that the upper")
    print("bound drifts into the tail. That drift only WIDENS the clipping")
    print("range, a utility cost with no privacy cost, which is acceptable")
    print("for a baseline. Use log_space=True for heavy-tailed columns and")
    print("the tightest schema-level outer range that is defensible.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="DP quantile bounds demo")
    p.add_argument("--seed", type=int, default=20260704)
    demo(p.parse_args().seed)
