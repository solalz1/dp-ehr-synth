"""A small synthetic 'clinical-like' dataset for smoke tests and CI.

This is NOT an experimental dataset for the thesis. Its only purpose is to
exercise the full pipeline (generation -> metrics -> aggregation -> plots)
quickly and deterministically, with a known, injected subgroup disparity so
the fairness code path is meaningfully tested.

Design: outcome depends on age, two 'lab' values, a comorbidity count, and
a group-dependent label-noise term that makes the minority group harder to
predict (mimicking the Obermeyer-style measurement bias discussed in the
thesis: the signal is weaker for the focal group, not the base rate alone).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import DatasetBundle, register_dataset


@register_dataset("toy")
def load_toy(
    data_path: str | None = None,
    n: int = 4000,
    seed: int = 7,
    minority_share: float = 0.15,
    **_,
) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    race = rng.choice(
        ["White", "Black", "Other/Unknown"],
        size=n,
        p=[1 - minority_share - 0.10, minority_share, 0.10],
    )
    sex = rng.choice(["F", "M"], size=n)
    insurance = rng.choice(["Private", "Medicare", "Medicaid"], size=n, p=[0.5, 0.3, 0.2])
    age = np.clip(rng.normal(64, 16, n), 18, 95)
    lab_a = rng.normal(1.0, 0.35, n) + 0.004 * (age - 64)
    lab_b = rng.normal(140.0, 12.0, n)
    comorb = rng.poisson(1.6, n).clip(0, 8)

    logit = (
        -3.2
        + 0.035 * (age - 64)
        + 1.1 * (lab_a - 1.0)
        + 0.02 * (lab_b - 140)
        + 0.35 * comorb
    )
    # Weaker signal for the focal minority: shrink the individual signal and
    # add noise, so per-group AUROC differs even at equal base rates.
    focal = race == "Black"
    logit = np.where(focal, 0.55 * logit + rng.normal(0, 0.9, n), logit)
    p = 1 / (1 + np.exp(-logit))
    y = (rng.uniform(size=n) < p).astype(int)

    df = pd.DataFrame(
        {
            "race": race,
            "sex": sex,
            "insurance": insurance,
            "age": age.round(1),
            "lab_a": lab_a.round(3),
            "lab_b": lab_b.round(1),
            "n_comorbidities": comorb,
            "outcome": y,
        }
    )
    return DatasetBundle(
        name="toy",
        df=df,
        target="outcome",
        categorical=["race", "sex", "insurance"],
        continuous=["age", "lab_a", "lab_b", "n_comorbidities"],
        protected={"race": "Black", "sex": "F", "insurance": "Medicaid"},
        notes="Synthetic smoke-test data; not used for thesis results.",
    )
