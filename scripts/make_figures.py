#!/usr/bin/env python3
"""Render all thesis figures + LaTeX tables from aggregated CSVs.
Usage: python scripts/make_figures.py configs/<cfg>.yaml"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dp_ehr_synth.config import ExperimentConfig
from dp_ehr_synth.plotting.figures import make_all_figures
from dp_ehr_synth.plotting.tables import make_all_tables

if __name__ == "__main__":
    cfg = ExperimentConfig.from_yaml(sys.argv[1])
    make_all_figures(cfg.output_dir)
    make_all_tables(cfg.output_dir)
