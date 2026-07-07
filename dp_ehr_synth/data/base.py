"""Dataset abstraction.

Every loader returns a :class:`DatasetBundle` with a single flat dataframe
(features + protected attributes + binary target), explicit column typing,
and the fairness axis declared up front. The experiment runner never needs
dataset-specific logic beyond this.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DatasetBundle:
    name: str
    df: pd.DataFrame
    target: str  # binary {0,1}
    categorical: list[str]  # feature columns (may include protected attrs)
    continuous: list[str]
    protected: dict[str, str] = field(default_factory=dict)
    # protected: {attribute_column: focal_group_value}, e.g. {"race": "Black"}
    notes: str = ""

    @property
    def feature_columns(self) -> list[str]:
        return self.categorical + self.continuous

    def validate(self) -> None:
        cols = set(self.df.columns)
        for c in self.feature_columns + [self.target]:
            if c not in cols:
                raise ValueError(f"{self.name}: missing column {c!r}")
        tgt = set(pd.unique(self.df[self.target].dropna()))
        if not tgt.issubset({0, 1}):
            raise ValueError(f"{self.name}: target must be binary 0/1, got {tgt}")
        for attr in self.protected:
            if attr not in cols:
                raise ValueError(f"{self.name}: protected column {attr!r} missing")
        overlap = set(self.categorical) & set(self.continuous)
        if overlap:
            raise ValueError(f"{self.name}: columns typed twice: {overlap}")

    def split(
        self, test_size: float, seed: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Stratified train/test split on the target.

        The split seed is fixed per experiment (not per run) so that every
        generator family and every epsilon sees the same real train/test
        partition; only generator randomness varies across runs.
        """
        strat = self.df[self.target]
        train, test = train_test_split(
            self.df,
            test_size=test_size,
            random_state=seed,
            stratify=strat,
        )
        return train.reset_index(drop=True), test.reset_index(drop=True)


_REGISTRY: dict[str, Callable[..., DatasetBundle]] = {}


def register_dataset(name: str):
    def deco(fn):
        _REGISTRY[name] = fn
        return fn

    return deco


def load_dataset(name: str, data_path: str | None = None, **kw) -> DatasetBundle:
    # Import loaders lazily so a missing optional dependency in one loader
    # never blocks the others.
    from . import toy, uci_diabetes, mimic  # noqa: F401

    if name not in _REGISTRY:
        raise KeyError(f"Unknown dataset {name!r}. Known: {sorted(_REGISTRY)}")
    bundle = _REGISTRY[name](data_path=data_path, **kw)
    bundle.validate()
    return bundle


def coarsen_race(series: pd.Series) -> pd.Series:
    """Map free-text race/ethnicity strings to five coarse groups.

    Grouping follows common MIMIC practice (e.g. the MIT-LCP concepts):
    WHITE* -> White, BLACK* -> Black, HISPANIC*/SOUTH AMERICAN -> Hispanic,
    ASIAN* -> Asian, everything else (incl. UNKNOWN, DECLINED, OTHER,
    Native groups too small to analyse separately) -> Other/Unknown.
    The coarse groups are what the fairness axis conditions on; the mapping
    is deliberately conservative and documented in the thesis.
    """
    s = series.astype(str).str.upper().str.strip()

    def _map(v: str) -> str:
        if v.startswith("WHITE") or v in {"PORTUGUESE"}:
            return "White"
        if v.startswith("BLACK") or "AFRICAN" in v:
            return "Black"
        if v.startswith("HISPANIC") or "SOUTH AMERICAN" in v or v == "LATINO":
            return "Hispanic"
        if v.startswith("ASIAN"):
            return "Asian"
        return "Other/Unknown"

    return s.map(_map)


def make_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)
