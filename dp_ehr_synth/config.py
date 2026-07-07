"""Configuration loading and shared constants for dp-ehr-synth.

Conventions used throughout the codebase:

* ``epsilon`` is a float; ``math.inf`` denotes the non-private baseline.
  In YAML configs it is written as the string ``"inf"``.
* ``delta`` defaults to min(1e-5, 1/N) where N is the size of the
  generator's training set, per the common "delta << 1/N" rule.
* All randomness is controlled by explicit integer seeds passed down
  from the experiment runner.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

EPS_INF = math.inf

# smartnoise-synth cannot take epsilon = inf; we use a very large finite
# budget as the "no meaningful privacy" proxy for those backends. This is
# the same convention used by e.g. Ganev et al. (2022). Documented in the
# thesis methodology.
EPS_INF_PROXY = 1.0e6


def parse_epsilon(value: Any) -> float:
    if isinstance(value, str) and value.strip().lower() in {"inf", "infinity"}:
        return EPS_INF
    eps = float(value)
    if eps <= 0:
        raise ValueError(f"epsilon must be positive, got {eps}")
    return eps


def default_delta(n_train: int, cap: float = 1e-5) -> float:
    """delta = min(cap, 1/(10*N)); always << 1/N."""
    return min(cap, 1.0 / (10.0 * max(n_train, 1)))


@dataclass
class ExperimentConfig:
    """Parsed view of a YAML experiment config."""

    dataset: str
    data_path: str | None
    output_dir: str
    families: list[str]
    epsilons: list[float]
    seeds: list[int]
    test_size: float = 0.3
    downstream_model: str = "gbm"  # "gbm" | "logreg"
    n_synth: int | None = None  # default: len(train)
    delta: float | None = None  # default: rule-of-thumb from n_train
    preprocessor_eps_fraction: float = 0.1  # snsynth continuous-binning share
    eps_inf_proxy: float | None = None  # override EPS_INF_PROXY for snsynth inf runs
    focal_attribute: str | None = None  # e.g. "race"
    focal_group: str | None = None  # e.g. "Black"
    generator_params: dict = field(default_factory=dict)
    mitigation: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    @staticmethod
    def from_yaml(path: str | Path) -> "ExperimentConfig":
        with open(path) as fh:
            raw = yaml.safe_load(fh)
        return ExperimentConfig(
            dataset=raw["dataset"],
            data_path=raw.get("data_path"),
            output_dir=raw.get("output_dir", "results"),
            families=list(raw["families"]),
            epsilons=[parse_epsilon(e) for e in raw["epsilons"]],
            seeds=[int(s) for s in raw["seeds"]],
            test_size=float(raw.get("test_size", 0.3)),
            downstream_model=raw.get("downstream_model", "gbm"),
            n_synth=raw.get("n_synth"),
            delta=raw.get("delta"),
            preprocessor_eps_fraction=float(
                raw.get("preprocessor_eps_fraction", 0.1)
            ),
            eps_inf_proxy=(float(raw["eps_inf_proxy"])
                           if raw.get("eps_inf_proxy") is not None else None),
            focal_attribute=raw.get("focal_attribute"),
            focal_group=raw.get("focal_group"),
            generator_params=raw.get("generator_params", {}) or {},
            mitigation=raw.get("mitigation", {}) or {},
            raw=raw,
        )

    def epsilon_label(self, eps: float) -> str:
        return "inf" if math.isinf(eps) else f"{eps:g}"
