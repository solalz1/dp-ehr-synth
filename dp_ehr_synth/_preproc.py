"""Shared tabular preprocessing (one place, so every consumer agrees)."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler


def make_tabular_preprocessor(
    categorical: list[str], continuous: list[str], scale: str = "standard"
):
    """OneHot(handle_unknown=ignore) + scaler.

    ``handle_unknown='ignore'`` matters: synthetic data can emit category
    values absent from the real split and vice versa; the encoder must not
    crash or leak that mismatch into an exception path.
    ``scale='minmax'`` is used for the distance-based privacy metrics so no
    single wide-range column dominates the metric space.
    """
    scaler = StandardScaler() if scale == "standard" else MinMaxScaler()
    return ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(categorical),
            ),
            ("num", Pipeline([("scale", scaler)]), list(continuous)),
        ],
        remainder="drop",
    )
