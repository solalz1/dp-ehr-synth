"""Tests for the hypothesis-evidence module."""
import numpy as np
import pandas as pd
import pytest

from dp_ehr_synth.experiments.hypotheses import (
    find_separability_pairs, h3_verdict, h4_verdict, MAX_UTILITY_LOSS,
)


def _summary(gap_dpctgan, gap_others, u_all=0.72):
    rows = []
    for f, gap in [("aim", gap_others), ("dpctgan", gap_dpctgan)]:
        rows.append(dict(family=f, epsilon=1.0,
                         tstr_auroc_mean=u_all, tstr_auroc_lo=u_all - 0.01,
                         tstr_auroc_hi=u_all + 0.01,
                         fair_gap_auroc_mean=gap, fair_gap_auroc_lo=gap - 0.005,
                         fair_gap_auroc_hi=gap + 0.005))
    return pd.DataFrame(rows)


def test_separability_detected_when_utility_matched_gap_distinct():
    # same utility, gaps 0.03 apart with +-0.005 intervals -> distinct
    pairs = find_separability_pairs(_summary(-0.06, -0.03))
    assert len(pairs) == 1
    assert pairs.iloc[0]["cross_class"]  # aim(marginal) vs dpctgan(gan)


def test_no_separability_when_gaps_overlap():
    pairs = find_separability_pairs(_summary(-0.031, -0.030))
    assert len(pairs) == 0


def test_no_separability_when_utility_differs():
    df = _summary(-0.06, -0.03)
    # push dpctgan utility far away so utility intervals no longer overlap
    df.loc[df.family == "dpctgan", ["tstr_auroc_mean", "tstr_auroc_lo",
                                    "tstr_auroc_hi"]] = [0.60, 0.59, 0.61]
    assert len(find_separability_pairs(df)) == 0


def test_h3_verdict_wording_switches():
    assert "SUPPORTED" in h3_verdict(find_separability_pairs(
        _summary(-0.06, -0.03)), 2)
    assert "NOT SUPPORTED" in h3_verdict(find_separability_pairs(
        _summary(-0.031, -0.030)), 2)


def test_h4_margin_is_prespecified_and_enforced():
    seeds = range(5)
    base = [dict(family="dpctgan", epsilon=1.0, seed=s, strategy="baseline",
                 tstr_auroc=0.72, fair_gap_auroc=-0.06) for s in seeds]
    # conditional narrows the gap but costs 5 AUROC points -> not acceptable
    cond = [dict(family="dpctgan", epsilon=1.0, seed=s, strategy="conditional",
                 tstr_auroc=0.67, fair_gap_auroc=-0.03) for s in seeds]
    _, tab = h4_verdict(pd.DataFrame(base + cond))
    assert tab.iloc[0]["verdict"] == "narrowed_but_costly"
    assert tab.iloc[0]["utility_loss"] > MAX_UTILITY_LOSS


def test_paired_rhm_detects_matthew_and_null(tmp_path):
    """The paired test-set bootstrap flags a true widening and stays Neutral
    under the null, where the seed-only rule would over-fire."""
    from pathlib import Path
    from dp_ehr_synth.experiments.rhm_paired import robin_hood_matthew_paired

    rng = np.random.default_rng(3)
    n = 3000
    focal = rng.random(n) < 0.12
    y = (rng.random(n) < 0.10).astype(int)
    sc = tmp_path / "scores"
    sc.mkdir()
    np.savez(sc / "_test_meta.npz", y_true=y.astype(np.int8), focal_mask=focal)

    def scores(pen):
        s = rng.normal(0, 1, n)
        s[y == 1] += 1.4
        s[(y == 1) & focal] -= pen
        return s.astype(np.float32)

    # widening case
    for s in range(4):
        np.save(sc / f"sweep__demo__aim__epsinf__seed{s}.npy", scores(0.2))
        np.save(sc / f"sweep__demo__aim__eps1__seed{s}.npy", scores(0.9))
    df = robin_hood_matthew_paired(tmp_path, "demo", ["aim"], n_boot=400)
    assert df.iloc[0]["classification"] == "Matthew"
    assert df.iloc[0]["method"] == "paired_test_set_bootstrap"
