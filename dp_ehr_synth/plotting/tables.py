"""LaTeX (booktabs) table export for the thesis and Appendix A.2.

Like the figures, tables are rendered exclusively from the aggregated CSVs:
if a number is in the thesis, it exists in results.csv with a run id behind
it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_METRIC_LABELS = {
    "tstr_auroc": "AUROC (TSTR)",
    "tstr_auprc": "AUPRC (TSTR)",
    "tstr_brier": "Brier",
    "tstr_ece": "ECE",
    "priv_mia_auc": "MIA AUC",
    "fid_detection_auc": "Detection AUC",
    "fair_gap_auroc": "Focal AUROC gap",
    "fair_eo_diff": "Equalized-odds diff.",
    "fair_representation_ratio": "Repr. ratio",
}


def _fmt_ci(mean, lo, hi, nd=3):
    if not np.isfinite(mean):
        return "--"
    return f"{mean:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def _eps_label(e: float) -> str:
    return r"$\infty$" if np.isinf(e) else f"{e:g}"


def summary_to_latex(
    summary: pd.DataFrame,
    metrics: list[str],
    caption: str,
    label: str,
) -> str:
    cols = "ll" + "c" * len(metrics)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        "Family & $\\varepsilon$ & "
        + " & ".join(_METRIC_LABELS.get(m, m) for m in metrics)
        + r" \\",
        r"\midrule",
    ]
    for fam, g in summary.groupby("family"):
        g = g.sort_values("epsilon")
        for i, (_, r) in enumerate(g.iterrows()):
            fam_cell = fam.replace("_", r"\_") if i == 0 else ""
            cells = [
                _fmt_ci(
                    r.get(f"{m}_mean", np.nan),
                    r.get(f"{m}_lo", np.nan),
                    r.get(f"{m}_hi", np.nan),
                )
                for m in metrics
            ]
            lines.append(
                f"{fam_cell} & {_eps_label(r['epsilon'])} & "
                + " & ".join(cells)
                + r" \\"
            )
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def rhm_to_latex(rhm: pd.DataFrame, caption: str, label: str) -> str:
    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\small",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\begin{tabular}{llcc}", r"\toprule",
        r"Family & $\varepsilon$ & $\Delta|$gap$|$ [95\% CI] & Classification \\",
        r"\midrule",
    ]
    for fam, g in rhm.groupby("family"):
        for i, (_, r) in enumerate(g.sort_values("epsilon").iterrows()):
            fam_cell = fam.replace("_", r"\_") if i == 0 else ""
            lines.append(
                f"{fam_cell} & {_eps_label(r['epsilon'])} & "
                f"{_fmt_ci(r['delta_abs_gap_mean'], r['delta_abs_gap_lo'], r['delta_abs_gap_hi'])} & "
                f"{r['classification']} \\\\"
            )
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def make_all_tables(output_dir: str | Path):
    out = Path(output_dir)
    tex_dir = out / "tables"
    tex_dir.mkdir(exist_ok=True)
    summary = pd.read_csv(out / "summary.csv")

    (tex_dir / "main_results.tex").write_text(
        summary_to_latex(
            summary[summary["family"] != "trtr"],
            ["tstr_auroc", "priv_mia_auc", "fair_gap_auroc",
             "fair_representation_ratio"],
            caption=(
                "Utility, empirical privacy and fairness by generator family "
                "and privacy budget. Mean [bootstrap 95\\% CI] over seeds."
            ),
            label="tab:main-results",
        )
    )
    (tex_dir / "fidelity.tex").write_text(
        summary_to_latex(
            summary[summary["family"] != "trtr"],
            ["fid_detection_auc", "tstr_brier", "tstr_ece"],
            caption="Fidelity and calibration by family and privacy budget.",
            label="tab:fidelity",
        )
    )
    rhm_path = out / "robin_hood_matthew.csv"
    if rhm_path.exists():
        rhm = pd.read_csv(rhm_path)
        if not rhm.empty:
            (tex_dir / "robin_hood_matthew.tex").write_text(
                rhm_to_latex(
                    rhm,
                    caption=(
                        "Robin Hood / Matthew classification per family and "
                        "budget: change in the absolute focal AUROC gap "
                        "relative to the same family at $\\varepsilon=\\infty$ "
                        "(Ganev et al., 2022)."
                    ),
                    label="tab:rhm",
                )
            )
    print(f"LaTeX tables written to {tex_dir}")
