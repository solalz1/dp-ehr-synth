#!/usr/bin/env python3
"""End-to-end analysis for a completed sweep: aggregate, answer H1-H4, and
rank the DP generators across the three axes.

Usage:
    python scripts/run_analysis.py results/uci_diabetes

Steps:
    1. aggregate()            -> summary.csv, robin_hood_matthew.csv (paired), ...
    2. hypotheses.run()       -> hypotheses/  (H1-H4 verdicts + figures)
    3. model_ranking.run()    -> ranking/     (Pareto frontier, best model)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dp_ehr_synth.experiments.aggregate import aggregate
from dp_ehr_synth.experiments.hypotheses import run as run_hypotheses
from dp_ehr_synth.experiments.model_ranking import run as run_ranking
from dp_ehr_synth.experiments.run_mitigation import collect_mitigation


def main(out: str):
    out = Path(out)
    print("== 1/3 aggregate ==")
    aggregate(out)
    # Compact mitigation_runs/*.json -> mitigation.csv (what H4 reads). Safe to
    # repeat; no-op if the mitigation experiment was not run.
    if (out / "mitigation_runs").exists():
        m = collect_mitigation(out)
        print(f"   mitigation.csv: {len(m)} rows")
    print("\n== 2/3 hypotheses (H1-H4) ==")
    run_hypotheses(out)
    print("\n== 3/3 best-generator ranking ==")
    run_ranking(out)
    print(f"\nDone. See {out}/hypotheses/ and {out}/ranking/.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
