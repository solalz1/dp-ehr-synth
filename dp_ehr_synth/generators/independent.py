"""DP independent-marginals generator (sanity baseline).

Mechanism: one Laplace-noised histogram per column, sequential composition
across columns (per-column budget = epsilon / n_columns). Continuous columns
are discretised into ``n_bins`` uniform bins over bounds treated as public
(config-overridable); sampling draws a bin then a uniform value within it.

Accounting: adding/removing one record changes exactly one bin of each
column's histogram by 1, so each histogram has L1 sensitivity 1 and
Laplace(scale = 1/eps_col) gives eps_col-DP; sequential composition over
columns gives epsilon-DP in total (pure DP; delta unused).

Caveat, stated in the thesis: treating per-column min/max as public bounds
is a standard simplification; with unknown bounds a portion of the budget
would have to be spent on private quantile estimation.

Why include it at all: it is the weakest reasonable DP generator (all
inter-column structure destroyed), so it anchors the bottom of the fidelity
scale, and being pure numpy it lets the entire pipeline run and be tested
without torch. It is also the epsilon=inf exact-marginal sampler.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..data.base import DatasetBundle
from .base import BaseDPGenerator, register_generator


@register_generator
class IndependentMarginalsDP(BaseDPGenerator):
    name = "independent"

    def fit(self, train_df: pd.DataFrame, bundle: DatasetBundle) -> None:
        self._rng = np.random.default_rng(self.seed)
        n_bins = int(self.params.get("n_bins", 20))
        bounds = self.params.get("bounds", {})  # {col: (lo, hi)} public bounds
        cols = list(train_df.columns)
        eps_col = (
            self.epsilon / len(cols) if math.isfinite(self.epsilon) else math.inf
        )
        self._columns = cols
        self._models: dict[str, dict] = {}

        for col in cols:
            s = train_df[col]
            if col in bundle.continuous:
                lo, hi = bounds.get(col, (float(s.min()), float(s.max())))
                if hi <= lo:
                    hi = lo + 1e-9
                edges = np.linspace(lo, hi, n_bins + 1)
                counts, _ = np.histogram(s.to_numpy(dtype=float), bins=edges)
                self._models[col] = {
                    "kind": "cont",
                    "edges": edges,
                    "probs": self._privatise(counts, eps_col),
                }
            else:
                cats = pd.Index(sorted(s.astype(str).unique()))
                counts = (
                    s.astype(str).value_counts().reindex(cats).fillna(0).to_numpy()
                )
                self._models[col] = {
                    "kind": "cat",
                    "cats": cats,
                    "probs": self._privatise(counts, eps_col),
                }

    def _privatise(self, counts: np.ndarray, eps_col: float) -> np.ndarray:
        counts = counts.astype(float)
        if math.isfinite(eps_col):
            counts = counts + self._rng.laplace(0.0, 1.0 / eps_col, counts.shape)
        counts = np.clip(counts, 0.0, None)
        if counts.sum() <= 0:  # all mass noised away: fall back to uniform
            counts = np.ones_like(counts)
        return counts / counts.sum()

    def sample(self, n: int) -> pd.DataFrame:
        out = {}
        for col in self._columns:
            m = self._models[col]
            if m["kind"] == "cat":
                out[col] = self._rng.choice(m["cats"], size=n, p=m["probs"])
            else:
                idx = self._rng.choice(len(m["probs"]), size=n, p=m["probs"])
                lo, hi = m["edges"][idx], m["edges"][idx + 1]
                out[col] = self._rng.uniform(lo, hi)
        return pd.DataFrame(out, columns=self._columns)

    def privacy_accounting(self) -> str:
        if not self.is_private:
            return "epsilon=inf: exact marginals, no noise (non-private baseline)"
        return (
            f"pure eps-DP: Laplace histograms, eps/{len(self._columns)} per column, "
            "sequential composition; bounds treated as public"
        )
