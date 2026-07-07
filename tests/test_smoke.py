"""End-to-end smoke test on the toy dataset with the dependency-light
independent generator. Exercises: data loading, generation at finite and
infinite epsilon, all four metric groups, mitigation strategies,
aggregation (bootstrap CIs, Wilcoxon, RH/M classification), figures and
LaTeX tables. Runs with core requirements only (no torch/snsynth).

Run: python -m pytest tests/ -q       (or python tests/test_smoke.py)
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from dp_ehr_synth.config import ExperimentConfig, default_delta, parse_epsilon
from dp_ehr_synth.data.base import load_dataset
from dp_ehr_synth.experiments.aggregate import aggregate
from dp_ehr_synth.experiments.run_mitigation import run_mitigation
from dp_ehr_synth.experiments.run_sweep import collect_runs, run_sweep
from dp_ehr_synth.plotting.figures import make_all_figures
from dp_ehr_synth.plotting.tables import make_all_tables


def _cfg(tmp: Path) -> ExperimentConfig:
    return ExperimentConfig(
        dataset="toy",
        data_path=None,
        output_dir=str(tmp / "results"),
        families=["independent"],
        epsilons=[1.0, 8.0, math.inf],
        seeds=[0, 1],
        test_size=0.3,
        downstream_model="gbm",
        focal_attribute="race",
        focal_group="Black",
        mitigation={
            "families": ["independent"],
            "epsilons": [1.0],
            "strategies": ["baseline", "oversample", "conditional", "rebalance"],
        },
    )


def test_config_helpers():
    assert parse_epsilon("inf") == math.inf
    assert parse_epsilon("2") == 2.0
    assert default_delta(10_000) == 1e-5
    assert default_delta(1_000_000) == 1e-7


def test_dataset_bundle():
    b = load_dataset("toy")
    assert b.target == "outcome"
    assert set(b.df[b.target].unique()) == {0, 1}
    tr, te = b.split(0.3, 123)
    assert len(tr) + len(te) == len(b.df)
    # stratification: base rates within a point of each other
    assert abs(tr["outcome"].mean() - te["outcome"].mean()) < 0.02


def test_independent_generator_dp_vs_exact():
    from dp_ehr_synth.generators.base import make_generator

    b = load_dataset("toy")
    tr, _ = b.split(0.3, 123)
    g_inf = make_generator("independent", math.inf, 1e-5, 0)
    g_inf.fit(tr, b)
    s_inf = g_inf.sample(2000)
    # exact marginals: race shares close to real
    real_share = (tr["race"] == "Black").mean()
    synth_share = (s_inf["race"] == "Black").mean()
    assert abs(real_share - synth_share) < 0.05

    g_dp = make_generator("independent", 0.05, 1e-5, 0)  # heavy noise
    g_dp.fit(tr, b)
    s_dp = g_dp.sample(500)
    assert set(s_dp.columns) == set(tr.columns)
    assert "pure eps-DP" in g_dp.privacy_accounting()


def test_full_pipeline(tmp_path=None):
    tmp = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    cfg = _cfg(tmp)

    run_sweep(cfg)
    df = collect_runs(cfg.output_dir)
    # dpsgd_direct reference rows legitimately carry status=error when
    # torch is absent (recorded-not-dropped contract); everything else
    # must be ok.
    core = df[df["family"].isin(["independent", "trtr"])]
    assert (core["status"] == "ok").all(), core.get("error")
    sweep = df[df["family"] == "independent"]
    assert len(sweep) == 6
    for col in ("tstr_auroc", "priv_mia_auc", "fair_gap_auroc",
                "fid_detection_auc", "fair_representation_ratio"):
        assert col in sweep.columns
        assert sweep[col].notna().all()

    # utility ordering sanity: exact marginals should not beat TRTR ceiling
    trtr = df[df["family"] == "trtr"]["tstr_auroc"].iloc[0]
    assert sweep["tstr_auroc"].max() <= trtr + 0.05

    tables = aggregate(cfg.output_dir)
    assert not tables["summary"].empty
    rhm = tables["robin_hood_matthew"]
    assert set(rhm["classification"]).issubset({"RobinHood", "Matthew", "Neutral"})

    run_mitigation(cfg)
    mit_rows = list((Path(cfg.output_dir) / "mitigation_runs").glob("*.json"))
    assert len(mit_rows) == 2 * 4  # 2 seeds x 4 strategies

    make_all_figures(cfg.output_dir)
    make_all_tables(cfg.output_dir)
    figs = Path(cfg.output_dir) / "figures"
    assert (figs / "utility_vs_epsilon.pdf").exists()
    assert (figs / "pareto_trilemma.pdf").exists()
    tex = (Path(cfg.output_dir) / "tables" / "main_results.tex").read_text()
    assert "\\toprule" in tex and "independent" in tex


if __name__ == "__main__":
    test_config_helpers()
    test_dataset_bundle()
    test_independent_generator_dp_vs_exact()
    test_full_pipeline()
    print("ALL SMOKE TESTS PASSED")
