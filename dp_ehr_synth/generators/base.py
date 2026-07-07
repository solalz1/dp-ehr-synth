"""Generator interface.

A generator family is a callable registered under a short name; the runner
instantiates it with (epsilon, delta, seed, params), calls
``fit(train_df, bundle)`` then ``sample(n)``, and records
``privacy_accounting()`` verbatim into the results row so every run carries
its own accounting statement.
"""
from __future__ import annotations

import abc
import math

import pandas as pd

from ..data.base import DatasetBundle


class BaseDPGenerator(abc.ABC):
    name: str = "base"

    def __init__(self, epsilon: float, delta: float, seed: int, **params):
        self.epsilon = float(epsilon)
        self.delta = float(delta)
        self.seed = int(seed)
        self.params = params

    @property
    def is_private(self) -> bool:
        return math.isfinite(self.epsilon)

    @abc.abstractmethod
    def fit(self, train_df: pd.DataFrame, bundle: DatasetBundle) -> None: ...

    @abc.abstractmethod
    def sample(self, n: int) -> pd.DataFrame: ...

    def privacy_accounting(self) -> str:
        """Human-readable statement of how (epsilon, delta) is accounted."""
        return "unspecified"


_REGISTRY: dict[str, type[BaseDPGenerator]] = {}


def register_generator(cls: type[BaseDPGenerator]) -> type[BaseDPGenerator]:
    _REGISTRY[cls.name] = cls
    return cls


def make_generator(
    family: str, epsilon: float, delta: float, seed: int, **params
) -> BaseDPGenerator:
    # Lazy imports: torch- or snsynth-backed families only load their
    # dependencies when actually requested.
    from . import independent  # noqa: F401

    if family in {"aim", "mst", "dpctgan", "patectgan", "dpgan"}:
        from . import smartnoise_gens  # noqa: F401
    if family in {"dp_tvae"}:
        from . import dp_tvae  # noqa: F401

    if family not in _REGISTRY:
        raise KeyError(f"Unknown generator family {family!r}. Known: {sorted(_REGISTRY)}")
    return _REGISTRY[family](epsilon=epsilon, delta=delta, seed=seed, **params)
