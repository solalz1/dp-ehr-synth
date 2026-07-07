"""Wrappers around smartnoise-synth synthesizers.

Families exposed here:
* ``aim`` / ``mst``  — marginal/graphical-model methods (workload/PGM based;
  McKenna et al.). These stand in for the "PrivBayes-style" marginal family;
  AIM is the current state of the art of that lineage and is what we report
  as the marginal family in the thesis (PrivBayes itself is discussed in
  Related Work).
* ``dpctgan``        — DP-SGD-trained conditional tabular GAN (CTGAN + Opacus).
* ``patectgan``      — PATE-framework CTGAN (the PATE-GAN family; Jordon et
  al.'s teacher/student aggregation applied to CTGAN's architecture).
* ``dpgan``          — plain DP-WGAN.

Accounting is delegated to smartnoise-synth (Opacus RDP accountant for the
DP-SGD families; the analytic budget split of the marginal methods for
AIM/MST). ``preprocessor_eps`` — the slice of the budget spent privately
binning/encoding continuous columns — is taken OUT of the total ``epsilon``
passed to ``Synthesizer.create`` (verify against the pinned version; see
tests/test_snsynth_budget.py which asserts this behaviour when snsynth is
installed).

epsilon = inf is proxied by EPS_INF_PROXY (1e6): none of these backends
accept an infinite budget. At eps=1e6 the injected noise is negligible, so
the run measures the family's non-private ceiling. This convention follows
common practice (e.g. Ganev et al., 2022) and is stated in the thesis.

Version pin: smartnoise-synth >= 1.0.4 (see requirements-dp.txt). The fit
signature used below (categorical_columns / continuous_columns /
preprocessor_eps) is the 1.0.x API.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..config import EPS_INF_PROXY
from ..data.base import DatasetBundle
from .base import BaseDPGenerator, register_generator


class _SmartNoiseGenerator(BaseDPGenerator):
    snsynth_name: str = ""

    def fit(self, train_df: pd.DataFrame, bundle: DatasetBundle) -> None:
        try:
            from snsynth import Synthesizer
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                f"family {self.name!r} needs smartnoise-synth "
                "(pip install -r requirements-dp.txt)"
            ) from e

        # snsynth has no seed argument; it draws from numpy/torch global
        # state, which the runner seeds before calling fit().
        np.random.seed(self.seed)
        try:
            import torch

            torch.manual_seed(self.seed)
        except ImportError:
            pass

        # eps=inf is proxied by a large finite budget (default EPS_INF_PROXY=1e6).
        # It is overridable via params["inf_proxy"] because some snsynth/OpenDP
        # versions overflow (inf_exp) at 1e6 for the marginal families; the
        # smallest "still non-private" value is used there. See config.eps_inf_proxy.
        proxy = float(self.params.get("inf_proxy") or EPS_INF_PROXY)
        eps = self.epsilon if math.isfinite(self.epsilon) else proxy
        frac = float(self.params.get("preprocessor_eps_fraction", 0.1))
        pre_eps = eps * frac if bundle.continuous else 0.0

        # Optional public bounds ({col: (lo, hi)}). When given, continuous
        # columns are encoded with EXPLICIT bounds instead of snsynth's
        # private bounds inference. snsynth's approx_bounds needs a histogram
        # bin count of roughly 11/eps_col to succeed, which is unattainable
        # for small training sets (e.g. the per-group fits of the
        # 'conditional' mitigation: a few hundred rows against a threshold of
        # ~1000 at eps=1) — those fits would otherwise fail with
        # "could not find bounds" with near-certainty. Bounds passed here are
        # treated as public, the same simplification the independent and
        # dp_tvae families already make; the accounting string records it.
        self._public_bounds = {
            c: b for c, b in (self.params.get("public_bounds") or {}).items()
            if c in bundle.continuous
        }

        kwargs = dict(self.params.get("synth_kwargs", {}))
        # The GAN backends take cuda=True by default and fall back to CPU when
        # no GPU is visible, so per-worker CUDA_VISIBLE_DEVICES routes them to a
        # device with no code change here. Silence their per-epoch logging so a
        # highly parallel run does not flood stdout (logging only). dpgan's
        # constructor has no verbose parameter (snsynth 1.0.8), so it is
        # excluded — passing it would fail create() before the real,
        # documented opacus incompatibility is even reached.
        if self.snsynth_name in ("dpctgan", "patectgan"):
            kwargs.setdefault("verbose", False)
        self._synth = Synthesizer.create(
            self.snsynth_name, epsilon=eps, delta=self.delta, **kwargs
        )
        self._columns = list(train_df.columns)
        cat = [c for c in self._columns if c not in bundle.continuous]
        cont = [c for c in self._columns if c in bundle.continuous]

        constraints = None
        if self._public_bounds:
            # Mirror the transformers TableTransformer.create would pick for
            # each synthesizer style (aim/mst are 'cube', the GANs 'gan'),
            # only with explicit bounds so no inference budget is needed.
            from snsynth.transform import BinTransformer, MinMaxTransformer

            if self.snsynth_name in ("aim", "mst"):
                constraints = {
                    c: BinTransformer(bins=10, lower=float(lo), upper=float(hi))
                    for c, (lo, hi) in self._public_bounds.items()
                }
            else:
                constraints = {
                    c: MinMaxTransformer(lower=float(lo), upper=float(hi))
                    for c, (lo, hi) in self._public_bounds.items()
                }
            if set(self._public_bounds) == set(cont):
                pre_eps = 0.0  # nothing left to infer privately

        self._synth.fit(
            train_df,
            transformer=constraints,
            categorical_columns=cat,
            continuous_columns=cont,
            preprocessor_eps=pre_eps,
        )
        self._pre_eps = pre_eps

    def sample(self, n: int) -> pd.DataFrame:
        out = self._synth.sample(n)
        return pd.DataFrame(out, columns=self._columns)

    def privacy_accounting(self) -> str:
        base = (
            f"snsynth[{self.snsynth_name}] total eps={self.epsilon:g} "
            f"(preprocessor share {getattr(self, '_pre_eps', 0):.3g}), "
            f"delta={self.delta:g}"
        )
        if not math.isfinite(self.epsilon):
            proxy = float(self.params.get("inf_proxy") or EPS_INF_PROXY)
            base += f" [inf proxied as {proxy:g}]"
        if getattr(self, "_public_bounds", None):
            base += (
                "; continuous bounds treated as public "
                f"({len(self._public_bounds)} cols, no inference budget)"
            )
        return base


@register_generator
class AIMGenerator(_SmartNoiseGenerator):
    name = "aim"
    snsynth_name = "aim"


@register_generator
class MSTGenerator(_SmartNoiseGenerator):
    name = "mst"
    snsynth_name = "mst"


@register_generator
class DPCTGANGenerator(_SmartNoiseGenerator):
    name = "dpctgan"
    snsynth_name = "dpctgan"


@register_generator
class PATECTGANGenerator(_SmartNoiseGenerator):
    name = "patectgan"
    snsynth_name = "patectgan"


@register_generator
class DPGANGenerator(_SmartNoiseGenerator):
    name = "dpgan"
    snsynth_name = "dpgan"
