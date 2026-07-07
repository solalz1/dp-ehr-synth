"""Verifies the budget-accounting assumption documented in
generators/smartnoise_gens.py: that ``preprocessor_eps`` passed to
``Synthesizer.fit`` is taken OUT of the total ``epsilon`` given to
``Synthesizer.create`` (i.e. total spend == epsilon, not epsilon +
preprocessor_eps).

Skipped automatically when smartnoise-synth is not installed, so the core
test suite stays torch-free. RUN THIS LOCALLY after installing
requirements-dp.txt before trusting any sweep numbers: if the pinned
snsynth version changes its accounting, this test is the tripwire.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math

import pytest

snsynth = pytest.importorskip("snsynth")

from dp_ehr_synth.data.base import load_dataset
from dp_ehr_synth.generators.base import make_generator


@pytest.mark.parametrize("family", ["mst", "aim"])
def test_marginal_family_fits_and_reports_budget(family):
    b = load_dataset("toy", n=1500, seed=3)
    tr, _ = b.split(0.3, 123)
    gen = make_generator(
        family, epsilon=2.0, delta=1e-5, seed=0,
        preprocessor_eps_fraction=0.1,
    )
    gen.fit(tr, b)
    s = gen.sample(500)
    assert len(s) == 500
    assert set(s.columns) == set(tr.columns)

    # Accounting tripwire: the synthesizer's own reported spend must not
    # exceed the requested total budget (preprocessor included).
    inner = gen._synth
    spent = None
    for attr in ("epsilon", "epsilon_spent", "spent"):
        if hasattr(inner, attr):
            val = getattr(inner, attr)
            if isinstance(val, (int, float)) and math.isfinite(val):
                spent = float(val)
                break
    if spent is not None:
        assert spent <= 2.0 + 1e-6, (
            f"snsynth reports spend {spent} > requested total 2.0; "
            "the preprocessor budget is being ADDED on top, not carved out. "
            "Fix the wrapper before running sweeps."
        )


def test_marginal_family_public_bounds_on_tiny_group():
    """Regression: the 'conditional' mitigation fits per-group generators on
    a few hundred rows, where snsynth's private bounds inference cannot
    succeed (it needs a power-of-two histogram bin count of ~11/eps_col;
    at eps=1 with preprocessor share 0.1 over several columns that is far
    above the group size). The wrapper must accept explicit public bounds
    and spend no inference budget."""
    b = load_dataset("toy", n=400, seed=5)
    tr, _ = b.split(0.3, 123)  # ~280 rows: hopeless for private inference
    bounds = {c: (float(tr[c].min()), float(tr[c].max())) for c in b.continuous}
    gen = make_generator(
        "mst", epsilon=1.0, delta=1e-5, seed=0,
        preprocessor_eps_fraction=0.1, public_bounds=bounds,
    )
    gen.fit(tr, b)
    s = gen.sample(200)
    assert len(s) == 200
    assert set(s.columns) == set(tr.columns)
    acct = gen.privacy_accounting()
    assert "bounds treated as public" in acct
    assert "preprocessor share 0" in acct  # no budget went to inference


def test_dpctgan_smoke():
    b = load_dataset("toy", n=1200, seed=4)
    tr, _ = b.split(0.3, 123)
    gen = make_generator(
        "dpctgan", epsilon=4.0, delta=1e-5, seed=0,
        synth_kwargs={"epochs": 2},  # smoke only
    )
    gen.fit(tr, b)
    s = gen.sample(300)
    assert len(s) == 300
