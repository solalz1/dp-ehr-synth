"""Mitigation experiment runner (thesis §6.5).

Compares baseline vs {oversample, conditional, rebalance} for each family
at each configured epsilon, on the identical real split used by the sweep,
scoring the same utility/privacy/fairness suite so the three axes stay
comparable. Output rows carry strategy and the accounting note (including
the group-privacy caveat for oversampling).
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import pandas as pd

from ..config import ExperimentConfig, default_delta, parse_epsilon
from ..data.base import load_dataset
from ..metrics.fairness import fairness_report
from ..metrics.privacy import privacy_report
from ..metrics.utility import evaluate_downstream
from ..mitigation import generate_with_mitigation
from .run_sweep import SPLIT_SEED, _flatten_fairness, write_json_atomic

STRATEGIES = ["baseline", "oversample", "conditional", "rebalance"]


def mitigation_run_id(dataset, family, eps_label, seed, strat) -> str:
    return f"mit__{dataset}__{family}__eps{eps_label}__seed{seed}__{strat}"


def mitigation_row(
    cfg, bundle, train_df, test_df, attr, focal, delta, n_synth,
    target_share, family, eps, seed, strat,
) -> dict:
    """One mitigation cell (family, eps, seed, strategy). Identical computation
    to the original nested-loop body; factored out for parallel dispatch."""
    row = {
        "dataset": bundle.name, "family": family,
        "epsilon": eps, "epsilon_label": cfg.epsilon_label(eps),
        "seed": seed, "strategy": strat, "delta": delta,
        "status": "ok",
    }
    t0 = time.time()
    try:
        synth, note = generate_with_mitigation(
            strat, family, eps, delta, seed,
            train_df, bundle, attr, focal, n_synth,
            target_share=target_share,
            generator_params=dict(
                cfg.generator_params.get(family, {}),
                preprocessor_eps_fraction=cfg.preprocessor_eps_fraction,
                **({"inf_proxy": cfg.eps_inf_proxy}
                   if cfg.eps_inf_proxy is not None else {}),
            ),
        )
        row["accounting"] = note
        util, y_prob = evaluate_downstream(
            synth, test_df, bundle.target,
            bundle.categorical, bundle.continuous,
            model=cfg.downstream_model, seed=seed,
        )
        row.update({f"tstr_{k}": v for k, v in util.items()})
        row.update({
            f"priv_{k}": v
            for k, v in privacy_report(
                train_df, test_df, synth,
                bundle.categorical, bundle.continuous, seed,
            ).items()
        })
        row.update(_flatten_fairness(fairness_report(
            test_df, y_prob, bundle.target, attr, focal,
            synth_df=synth, train_df=train_df,
        )))
    except Exception:
        row["status"] = "error"
        row["error"] = traceback.format_exc()
    row["wall_time_s"] = round(time.time() - t0, 2)
    return row


def collect_mitigation(output_dir: str | Path) -> pd.DataFrame:
    """Compact mitigation_runs/*.json into mitigation.csv (mirrors
    run_sweep.collect_runs for the sweep). This is what hypotheses.run() reads
    for the H4 verdict."""
    out = Path(output_dir)
    runs_dir = out / "mitigation_runs"
    rows = []
    for p in sorted(runs_dir.glob("*.json")):
        data = json.loads(p.read_text())
        rows.extend(data if isinstance(data, list) else [data])
    df = pd.DataFrame(rows)
    df.to_csv(out / "mitigation.csv", index=False)
    return df


def run_mitigation(cfg: ExperimentConfig) -> Path:
    out = Path(cfg.output_dir)
    runs_dir = out / "mitigation_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_dataset(cfg.dataset, data_path=cfg.data_path)
    train_df, test_df = bundle.split(cfg.test_size, SPLIT_SEED)
    attr = cfg.focal_attribute or next(iter(bundle.protected))
    focal = cfg.focal_group or bundle.protected[attr]
    delta = cfg.delta if cfg.delta is not None else default_delta(len(train_df))
    n_synth = cfg.n_synth or len(train_df)

    mit = cfg.mitigation
    families = mit.get("families", cfg.families)
    epsilons = [e for e in cfg.epsilons if e != float("inf")]
    epsilons = [parse_epsilon(e) for e in mit.get("epsilons", epsilons)]
    strategies = mit.get("strategies", STRATEGIES)
    target_share = mit.get("target_share")

    total = len(families) * len(epsilons) * len(cfg.seeds) * len(strategies)
    done = 0
    for family in families:
        for eps in epsilons:
            for seed in cfg.seeds:
                for strat in strategies:
                    done += 1
                    rid = mitigation_run_id(
                        bundle.name, family, cfg.epsilon_label(eps), seed, strat
                    )
                    path = runs_dir / f"{rid}.json"
                    if path.exists():
                        print(f"[{done}/{total}] skip {rid}")
                        continue
                    print(f"[{done}/{total}] {rid}")
                    row = mitigation_row(
                        cfg, bundle, train_df, test_df, attr, focal, delta,
                        n_synth, target_share, family, eps, seed, strat,
                    )
                    write_json_atomic(path, row)
    collect_mitigation(out)
    return runs_dir
