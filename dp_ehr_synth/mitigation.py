"""Subgroup-aware generation (thesis §6.5, the mitigation experiment).

Three strategies, each with an explicit privacy-accounting statement:

* ``oversample`` (pre-processing). Duplicate focal-group training rows up
  to ``target_share`` BEFORE fitting the generator. Accounting caveat,
  stated honestly: duplicating a person's record k times multiplies the
  sensitivity of that record, so a nominally eps-DP mechanism run on the
  duplicated data guarantees only (k*eps)-DP for duplicated individuals
  (group privacy). The experiment therefore reports the effective worst-
  case epsilon alongside the nominal one; the thesis discusses this as the
  hidden price of naive reweighting.

* ``conditional`` (in-processing). Partition the training data by the
  protected attribute and fit ONE generator per group, each with the full
  (epsilon, delta): because the partitions are disjoint, parallel
  composition applies and the overall release is still (epsilon, delta)-DP.
  Each per-group generator sees fewer rows, so DP noise per group is
  relatively larger; whether the fairness gain survives that is exactly
  the empirical question. Synthetic group sizes are set to the REAL group
  proportions (or to config-specified shares).

* ``rebalance`` (post-processing). Generate as usual, then resample the
  synthetic data to restore real group proportions. Pure post-processing:
  by post-processing immunity the epsilon is untouched. This can only fix
  representation, not per-group quality; it is the cheap control the two
  other strategies must beat.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .data.base import DatasetBundle
from .generators.base import make_generator


def _shares(df: pd.DataFrame, attribute: str) -> pd.Series:
    return df[attribute].astype(str).value_counts(normalize=True)


def generate_with_mitigation(
    strategy: str,
    family: str,
    epsilon: float,
    delta: float,
    seed: int,
    train_df: pd.DataFrame,
    bundle: DatasetBundle,
    attribute: str,
    focal_group: str,
    n_synth: int,
    target_share: float | None = None,
    generator_params: dict | None = None,
) -> tuple[pd.DataFrame, str]:
    """Returns (synthetic_df, accounting_note)."""
    generator_params = generator_params or {}
    rng = np.random.default_rng(seed)

    if strategy == "baseline":
        gen = make_generator(family, epsilon, delta, seed, **generator_params)
        gen.fit(train_df, bundle)
        return gen.sample(n_synth), gen.privacy_accounting()

    if strategy == "oversample":
        share = _shares(train_df, attribute).get(str(focal_group), 0.0)
        tgt = target_share if target_share is not None else min(2 * share, 0.5)
        focal = train_df[train_df[attribute].astype(str) == str(focal_group)]
        rest = train_df[train_df[attribute].astype(str) != str(focal_group)]
        if len(focal) == 0 or tgt <= share:
            k = 1
            boosted = train_df
        else:
            n_focal_target = int(round(tgt / (1 - tgt) * len(rest)))
            k = max(1, math.ceil(n_focal_target / len(focal)))
            reps = focal.sample(
                n_focal_target, replace=True, random_state=seed
            )
            boosted = (
                pd.concat([rest, reps], ignore_index=True)
                .sample(frac=1.0, random_state=seed)
                .reset_index(drop=True)
            )
        gen = make_generator(family, epsilon, delta, seed, **generator_params)
        gen.fit(boosted, bundle)
        eff = epsilon * k if math.isfinite(epsilon) else epsilon
        note = (
            f"{gen.privacy_accounting()} | oversample to share~{tgt:.2f}: "
            f"max duplication k={k}, group-privacy worst-case eps={eff:g} "
            "for duplicated individuals"
        )
        return gen.sample(n_synth), note

    if strategy == "conditional":
        groups = train_df[attribute].astype(str)
        shares = _shares(train_df, attribute)
        # Per-group fits can be a few hundred rows: far too small for
        # snsynth's private bounds inference (it needs a histogram bin count
        # of ~11/eps_col, i.e. ~1000 at eps=1), which would fail the whole
        # cell with "could not find bounds". Pass explicit bounds from the
        # pooled training split instead, treated as public — the same
        # simplification the independent and dp_tvae families already make
        # (snsynth families consume "public_bounds"; the others ignore it).
        pooled_bounds = {
            c: (float(train_df[c].min()), float(train_df[c].max()))
            for c in bundle.continuous
        }
        group_params = dict(generator_params, public_bounds=pooled_bounds)
        parts, notes = [], []
        for gi, gname in enumerate(shares.index):
            sub = train_df[groups == gname]
            if len(sub) < 10:
                continue  # too small to fit anything; folded into others' share
            n_g = int(round(n_synth * shares[gname]))
            if n_g == 0:
                continue
            gen = make_generator(
                family, epsilon, delta, seed + 1000 * gi, **group_params
            )
            gen.fit(sub.reset_index(drop=True), bundle)
            s = gen.sample(n_g)
            s[attribute] = gname  # generator may perturb it; pin the condition
            parts.append(s)
            notes.append(f"{gname}: n_train={len(sub)}")
        synth = pd.concat(parts, ignore_index=True).sample(
            frac=1.0, random_state=seed
        ).reset_index(drop=True)
        note = (
            f"per-group generators at eps={epsilon:g} each on DISJOINT data; "
            f"parallel composition => overall eps={epsilon:g}, delta={delta:g}; "
            "continuous bounds from the pooled training split treated as "
            f"public ({'; '.join(notes)})"
        )
        return synth, note

    if strategy == "rebalance":
        gen = make_generator(family, epsilon, delta, seed, **generator_params)
        gen.fit(train_df, bundle)
        raw = gen.sample(int(n_synth * 1.5))  # headroom for resampling
        shares = _shares(train_df, attribute)
        parts = []
        for gname, share in shares.items():
            pool = raw[raw[attribute].astype(str) == gname]
            n_g = int(round(n_synth * share))
            if n_g == 0:
                continue
            if len(pool) == 0:
                continue  # group entirely erased by the generator: recorded upstream
            parts.append(
                pool.sample(n_g, replace=len(pool) < n_g, random_state=seed)
            )
        synth = pd.concat(parts, ignore_index=True).sample(
            frac=1.0, random_state=seed
        ).reset_index(drop=True)
        note = (
            f"{gen.privacy_accounting()} | post-hoc rebalance to real shares "
            "(post-processing immunity: epsilon unchanged)"
        )
        return synth, note

    raise ValueError(f"unknown mitigation strategy {strategy!r}")
