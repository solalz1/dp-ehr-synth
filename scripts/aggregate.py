#!/usr/bin/env python3
"""Aggregate runs -> results.csv, summary.csv, tests, RH/M classification.
Usage: python scripts/aggregate.py configs/<cfg>.yaml"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dp_ehr_synth.config import ExperimentConfig
from dp_ehr_synth.experiments.aggregate import aggregate

if __name__ == "__main__":
    cfg = ExperimentConfig.from_yaml(sys.argv[1])
    aggregate(cfg.output_dir)
