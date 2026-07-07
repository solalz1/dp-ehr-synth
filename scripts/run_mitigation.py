#!/usr/bin/env python3
"""Run the mitigation experiment. Usage: python scripts/run_mitigation.py configs/<cfg>.yaml"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dp_ehr_synth.config import ExperimentConfig
from dp_ehr_synth.experiments.run_mitigation import run_mitigation

if __name__ == "__main__":
    cfg = ExperimentConfig.from_yaml(sys.argv[1])
    run_mitigation(cfg)
