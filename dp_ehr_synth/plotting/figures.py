"""Thesis figures. Every figure reads ONLY from results CSVs produced by
aggregate.py, so a figure can never contain a number the pipeline did not
compute. PDFs land in <output_dir>/figures/ ready for \\includegraphics.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INF_X = None  # x position for the epsilon=inf column, set per plot


def _eps_axis(eps: pd.Series):
    finite = sorted(e for e in eps.unique() if np.isfinite(e))
    inf_x = finite[-1] * 4 if finite else 1.0
    return finite, inf_x


def _x(eps, inf_x):
    return np.where(np.isinf(eps), inf_x, eps)


def plot_metric_vs_epsilon(
    summary: pd.DataFrame,
    metric: str,
    ylabel: str,
    out_path: Path,
    reference: float | None = None,
    reference_label: str = "TRTR ceiling",
):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    finite, inf_x = _eps_axis(summary["epsilon"])
    for fam, g in summary.groupby("family"):
        if fam == "trtr":
            continue
        g = g.sort_values("epsilon")
        x = _x(g["epsilon"].to_numpy(), inf_x)
        m, lo, hi = (g[f"{metric}_{s}"].to_numpy() for s in ("mean", "lo", "hi"))
        ax.plot(x, m, marker="o", label=fam)
        ax.fill_between(x, lo, hi, alpha=0.15)
    if reference is not None and np.isfinite(reference):
        ax.axhline(reference, ls="--", c="k", lw=1, label=reference_label)
    ax.set_xscale("log")
    ax.set_xticks(finite + [inf_x])
    ax.set_xticklabels([f"{e:g}" for e in finite] + [r"$\infty$"])
    ax.set_xlabel(r"privacy budget $\varepsilon$")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_pareto_trilemma(results: pd.DataFrame, out_path: Path):
    """The trilemma on one plot: x = MIA AUC (privacy risk), y = TSTR AUROC
    (utility), colour = |focal AUROC gap| (fairness). Each point is one
    (family, epsilon) mean."""
    ok = results[results["status"] == "ok"]
    g = (
        ok.groupby(["family", "epsilon"])
        .agg(
            mia=("priv_mia_auc", "mean"),
            auroc=("tstr_auroc", "mean"),
            gap=("fair_gap_auroc", lambda s: np.abs(s).mean()),
        )
        .reset_index()
        .dropna()
    )
    if g.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(
        g["mia"], g["auroc"], c=g["gap"], cmap="viridis", s=60,
        edgecolor="k", linewidth=0.4,
    )
    for _, r in g.iterrows():
        eps = r["epsilon"]
        lab = f"{r['family']}\n" + (r"$\varepsilon=\infty$" if np.isinf(eps)
                                    else rf"$\varepsilon={eps:g}$")
        ax.annotate(lab, (r["mia"], r["auroc"]), fontsize=5.5,
                    xytext=(3, 3), textcoords="offset points")
    ax.axvline(0.5, ls=":", c="grey", lw=1)
    ax.set_xlabel("membership-inference attack AUC (0.5 = no leakage)")
    ax.set_ylabel("TSTR AUROC")
    fig.colorbar(sc, label=r"|focal AUROC gap| (fairness)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_robin_hood_matthew(rhm: pd.DataFrame, out_path: Path):
    if rhm.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    finite, inf_x = _eps_axis(rhm["epsilon"])
    for fam, g in rhm.groupby("family"):
        g = g.sort_values("epsilon")
        ax.errorbar(
            g["epsilon"], g["delta_abs_gap_mean"],
            yerr=[
                g["delta_abs_gap_mean"] - g["delta_abs_gap_lo"],
                g["delta_abs_gap_hi"] - g["delta_abs_gap_mean"],
            ],
            marker="o", capsize=3, label=fam,
        )
    ax.axhline(0, c="k", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel(r"privacy budget $\varepsilon$")
    ax.set_ylabel(r"$\Delta$|focal AUROC gap| vs $\varepsilon=\infty$")
    ax.text(0.02, 0.95, "Matthew (gap widens)", transform=ax.transAxes,
            fontsize=8, va="top")
    ax.text(0.02, 0.05, "Robin Hood (gap narrows)", transform=ax.transAxes,
            fontsize=8, va="bottom")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def make_all_figures(output_dir: str | Path):
    out = Path(output_dir)
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    summary = pd.read_csv(out / "summary.csv")
    results = pd.read_csv(out / "results.csv")
    rhm_path = out / "robin_hood_matthew.csv"
    rhm = pd.read_csv(rhm_path) if rhm_path.exists() else pd.DataFrame()

    trtr = summary[summary["family"] == "trtr"]
    ceiling = float(trtr["tstr_auroc_mean"].iloc[0]) if len(trtr) else None

    plot_metric_vs_epsilon(
        summary, "tstr_auroc", "TSTR AUROC",
        figs / "utility_vs_epsilon.pdf", reference=ceiling,
    )
    plot_metric_vs_epsilon(
        summary, "priv_mia_auc", "MIA attack AUC",
        figs / "mia_vs_epsilon.pdf", reference=0.5,
        reference_label="no leakage (0.5)",
    )
    plot_metric_vs_epsilon(
        summary, "fair_representation_ratio",
        "focal representation ratio (synth/real)",
        figs / "representation_vs_epsilon.pdf", reference=1.0,
        reference_label="parity (1.0)",
    )
    plot_metric_vs_epsilon(
        summary, "fair_gap_auroc", "focal - rest AUROC gap",
        figs / "gap_vs_epsilon.pdf", reference=0.0, reference_label="no gap",
    )
    plot_pareto_trilemma(results, figs / "pareto_trilemma.pdf")
    plot_robin_hood_matthew(rhm, figs / "robin_hood_matthew.pdf")
    print(f"figures written to {figs}")
