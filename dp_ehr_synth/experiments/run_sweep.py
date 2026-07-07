"""The epsilon sweep (thesis §5.4 / §6.1-6.3).

For each (family, epsilon, seed):
  fit generator on the fixed real training split -> sample n_synth rows ->
  score utility (TSTR), fidelity, empirical privacy, fairness overlay ->
  append one flat row to results.

Design notes:
* The real train/test split is fixed ONCE per experiment (split_seed), so
  every cell of the grid is scored against identical real data; only
  generator randomness varies with the run seed.
* TRTR and the DP-SGD direct-classifier comparison are computed once per
  epsilon (not per family) and stored as pseudo-families "trtr" and
  "dpsgd_direct".
* Runs are resumable: each run writes results/runs/<run_id>.json and the
  runner skips ids that already exist. `aggregate.py` compacts them.
* A failed run (e.g. a GAN collapsing at eps=0.5) is recorded with
  status="error" and the traceback, not silently dropped: systematic
  failure at low epsilon is itself a finding.
"""
from __future__ import annotations

import json
import math
import time
import traceback
from pathlib import Path

import pandas as pd
import numpy as np

from ..config import ExperimentConfig, default_delta
from ..data.base import load_dataset
from ..generators.base import make_generator
from ..metrics.fairness import fairness_report
from ..metrics.fidelity import fidelity_report
from ..metrics.privacy import privacy_report
from ..metrics.utility import evaluate_downstream, score_predictions

SPLIT_SEED = 20260101  # split is infrastructure, not a treatment


def _run_id(dataset, family, eps_label, seed, tag="sweep"):
    return f"{tag}__{dataset}__{family}__eps{eps_label}__seed{seed}"


def write_json_atomic(path: Path, payload) -> None:
    """Write result JSON via tmp+rename: resume treats any existing file as a
    finished cell, so a process killed mid-write must not leave a truncated
    one behind (collect_runs would crash on it forever)."""
    import os

    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=str))
    os.replace(tmp, path)


def _flatten_fairness(rep: dict) -> dict:
    out = {f"fair_{k}": v for k, v in rep.items() if k != "per_group"}
    for g, s in rep["per_group"].items():
        safe = str(g).replace(" ", "_").replace("/", "_")
        for k, v in s.items():
            out[f"group_{safe}_{k}"] = v
    return out


def run_single(
    cfg: ExperimentConfig,
    bundle,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    family: str,
    epsilon: float,
    seed: int,
    scores_dir: Path | None = None,
    run_id: str | None = None,
) -> dict:
    delta = cfg.delta if cfg.delta is not None else default_delta(len(train_df))
    n_synth = cfg.n_synth or len(train_df)
    t0 = time.time()
    row = {
        "dataset": bundle.name,
        "family": family,
        "epsilon": epsilon,
        "epsilon_label": cfg.epsilon_label(epsilon),
        "seed": seed,
        "delta": delta,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "n_synth": n_synth,
        "status": "ok",
    }
    try:
        params = dict(cfg.generator_params.get(family, {}))
        params.setdefault(
            "preprocessor_eps_fraction", cfg.preprocessor_eps_fraction
        )
        if cfg.eps_inf_proxy is not None:
            params.setdefault("inf_proxy", cfg.eps_inf_proxy)
        gen = make_generator(family, epsilon, delta, seed, **params)
        gen.fit(train_df, bundle)
        synth = gen.sample(n_synth)
        row["accounting"] = gen.privacy_accounting()

        util, y_prob = evaluate_downstream(
            synth, test_df, bundle.target,
            bundle.categorical, bundle.continuous,
            model=cfg.downstream_model, seed=seed,
        )
        row.update({f"tstr_{k}": v for k, v in util.items()})

        row.update(
            {
                f"fid_{k}": v
                for k, v in fidelity_report(
                    train_df, synth, bundle.categorical, bundle.continuous, seed
                ).items()
            }
        )
        row.update(
            {
                f"priv_{k}": v
                for k, v in privacy_report(
                    train_df, test_df, synth,
                    bundle.categorical, bundle.continuous, seed,
                ).items()
            }
        )
        attr = cfg.focal_attribute or next(iter(bundle.protected))
        focal = cfg.focal_group or bundle.protected[attr]
        row.update(
            _flatten_fairness(
                fairness_report(
                    test_df, y_prob, bundle.target, attr, focal,
                    synth_df=synth, train_df=train_df,
                )
            )
        )

        # Persist the per-individual downstream scores on the FIXED test set.
        # These are what the corrected, paired test-set bootstrap for the
        # Robin Hood / Matthew classification consumes (see rhm_paired.py):
        # the seed-only bootstrap in aggregate.py cannot see test-set
        # sampling noise, so it under-reports the interval width.
        # Saved LAST so a score file exists only for status=ok runs and
        # rhm_paired can never mix in scores from failed cells.
        if scores_dir is not None and run_id is not None:
            scores_dir.mkdir(parents=True, exist_ok=True)
            np.save(scores_dir / f"{run_id}.npy",
                    np.asarray(y_prob, dtype=np.float32))
    except Exception:
        row["status"] = "error"
        row["error"] = traceback.format_exc()
    row["wall_time_s"] = round(time.time() - t0, 2)
    return row


def trtr_row(cfg, bundle, train_df, test_df) -> dict:
    """The TRTR (train-real/test-real) utility ceiling, computed once."""
    attr = cfg.focal_attribute or next(iter(bundle.protected))
    focal = cfg.focal_group or bundle.protected[attr]
    util, y_prob = evaluate_downstream(
        train_df, test_df, bundle.target,
        bundle.categorical, bundle.continuous,
        model=cfg.downstream_model, seed=SPLIT_SEED,
    )
    row = {
        "dataset": bundle.name, "family": "trtr",
        "epsilon": math.inf, "epsilon_label": "inf",
        "seed": SPLIT_SEED, "status": "ok",
        "n_train": len(train_df), "n_test": len(test_df),
        "accounting": "no privacy: train-real/test-real ceiling",
    }
    row.update({f"tstr_{k}": v for k, v in util.items()})
    row.update(_flatten_fairness(fairness_report(
        test_df, y_prob, bundle.target, attr, focal,
    )))
    return row


def dpsgd_row(cfg, bundle, train_df, test_df, eps, seed) -> dict:
    """One directly-trained DP-SGD classifier cell (pseudo-family dpsgd_direct).

    Identical computation to the original per-(eps, seed) loop body; factored
    out so the parallel driver can dispatch each cell independently.
    """
    attr = cfg.focal_attribute or next(iter(bundle.protected))
    focal = cfg.focal_group or bundle.protected[attr]
    delta = cfg.delta if cfg.delta is not None else default_delta(len(train_df))
    r = {
        "dataset": bundle.name, "family": "dpsgd_direct",
        "epsilon": eps, "epsilon_label": cfg.epsilon_label(eps),
        "seed": seed, "delta": delta,
        "n_train": len(train_df), "n_test": len(test_df),
        "status": "ok",
    }
    t0 = time.time()
    try:
        from ..models.dpsgd_classifier import DPSGDClassifier

        clf = DPSGDClassifier(
            eps, delta, seed,
            **cfg.generator_params.get("dpsgd_direct", {}),
        ).fit(train_df, bundle.target, bundle.categorical, bundle.continuous)
        y_prob = clf.predict_proba(test_df)
        r["accounting"] = clf.accounting
        r.update({
            f"tstr_{k}": v
            for k, v in score_predictions(
                test_df[bundle.target].to_numpy(), y_prob
            ).items()
        })
        r.update(_flatten_fairness(fairness_report(
            test_df, y_prob, bundle.target, attr, focal,
        )))
    except Exception:
        r["status"] = "error"
        r["error"] = traceback.format_exc()
    r["wall_time_s"] = round(time.time() - t0, 2)
    return r


def run_reference_rows(cfg, bundle, train_df, test_df) -> list[dict]:
    """TRTR ceiling + directly-trained DP-SGD classifier per epsilon."""
    rows = [trtr_row(cfg, bundle, train_df, test_df)]
    for eps in cfg.epsilons:
        for seed in cfg.seeds:
            rows.append(dpsgd_row(cfg, bundle, train_df, test_df, eps, seed))
    return rows


def run_sweep(cfg: ExperimentConfig, include_reference: bool = True) -> Path:
    out = Path(cfg.output_dir)
    runs_dir = out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_dataset(cfg.dataset, data_path=cfg.data_path)
    train_df, test_df = bundle.split(cfg.test_size, SPLIT_SEED)

    # Persist the fixed test set's labels and protected-group membership once,
    # so the paired test-set bootstrap (rhm_paired.py) can align every saved
    # score vector to the same individuals.
    scores_dir = out / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    attr0 = cfg.focal_attribute or next(iter(bundle.protected))
    focal0 = cfg.focal_group or bundle.protected[attr0]
    np.savez(
        scores_dir / "_test_meta.npz",
        y_true=test_df[bundle.target].to_numpy().astype(np.int8),
        focal_mask=(test_df[attr0].astype(str) == str(focal0)).to_numpy(),
    )

    if include_reference:
        ref_path = runs_dir / f"reference__{bundle.name}.json"
        if not ref_path.exists():
            ref_rows = run_reference_rows(cfg, bundle, train_df, test_df)
            write_json_atomic(ref_path, ref_rows)
            print(f"[ref] wrote {len(ref_rows)} reference rows")

    total = len(cfg.families) * len(cfg.epsilons) * len(cfg.seeds)
    done = 0
    for family in cfg.families:
        for eps in cfg.epsilons:
            for seed in cfg.seeds:
                done += 1
                rid = _run_id(bundle.name, family, cfg.epsilon_label(eps), seed)
                path = runs_dir / f"{rid}.json"
                if path.exists():
                    print(f"[{done}/{total}] skip {rid} (exists)")
                    continue
                print(f"[{done}/{total}] {rid}")
                row = run_single(
                    cfg, bundle, train_df, test_df, family, eps, seed,
                    scores_dir=scores_dir, run_id=rid,
                )
                write_json_atomic(path, row)
                if row["status"] != "ok":
                    print(f"    -> ERROR (recorded): {row['error'].splitlines()[-1]}")
    return runs_dir


def collect_runs(output_dir: str | Path) -> pd.DataFrame:
    runs_dir = Path(output_dir) / "runs"
    rows = []
    for p in sorted(runs_dir.glob("*.json")):
        data = json.loads(p.read_text())
        rows.extend(data if isinstance(data, list) else [data])
    df = pd.DataFrame(rows)
    csv = Path(output_dir) / "results.csv"
    df.to_csv(csv, index=False)
    return df
