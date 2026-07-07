#!/usr/bin/env python3
"""Produce per-hypothesis verdicts and figures from an aggregated sweep.

Usage:
    python scripts/run_hypotheses.py <output_dir>

Reads <output_dir>/summary.csv (and robin_hood_matthew.csv, mitigation.csv if
present), writes verdicts and figures under <output_dir>/hypotheses/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dp_ehr_synth.experiments.hypotheses import run

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    run(sys.argv[1])
