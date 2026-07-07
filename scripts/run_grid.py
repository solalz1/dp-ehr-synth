#!/usr/bin/env python3
"""Run the FULL grid (sweep + mitigation) in parallel across a whole machine.

Same cells, seeds, epsilons, metrics and accounting as the sequential
run_sweep.py + run_mitigation.py — only the orchestration changes. Auto-detects
CPU cores and NVIDIA GPUs; override with the flags below.

    # auto: use all cores, one worker-set per GPU
    python scripts/run_grid.py configs/uci_diabetes.yaml

    # explicit sizing (e.g. g6.24xlarge: 96 vCPU, 4x L4)
    python scripts/run_grid.py configs/uci_diabetes.yaml \
        --cpu-workers 84 --gpus 4 --procs-per-gpu 3

    # bit-reproducible CPU-only run (no GPU RNG divergence)
    python scripts/run_grid.py configs/uci_diabetes.yaml --gpu-workers 0

Then analyse exactly as before:
    python scripts/run_analysis.py results/uci_diabetes
"""
import os

# Pin per-process math threads BEFORE numpy / sklearn / BLAS load, so the many
# single-threaded workers do not oversubscribe the cores. Parallelism is across
# cells, not within them.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
# JAX/XLA (used by mbi -> aim/mst) ignores OMP_NUM_THREADS and spawns its own
# Eigen threadpool; pin it to 1 too so the ~100 AIM cells parallelise cleanly
# across cores instead of each grabbing ~6. Higher throughput than fewer,
# fatter fits when there are far more cells than cores.
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
)

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dp_ehr_synth.experiments.parallel import run_grid


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--cpu-workers", type=int, default=None,
                    help="CPU pool size (default: cores - gpu_workers)")
    ap.add_argument("--gpu-workers", type=int, default=None,
                    help="GPU pool size (default: gpus * procs-per-gpu; 0 = CPU only)")
    ap.add_argument("--gpus", type=int, default=None,
                    help="number of GPUs to use (default: auto-detect via nvidia-smi)")
    ap.add_argument("--procs-per-gpu", type=int, default=3,
                    help="worker processes per GPU (default: 3)")
    ap.add_argument("--no-sweep", action="store_true", help="skip the sweep")
    ap.add_argument("--no-mitigation", action="store_true",
                    help="skip the mitigation experiment")
    a = ap.parse_args()

    run_grid(
        a.config,
        cpu_workers=a.cpu_workers,
        gpu_workers=a.gpu_workers,
        n_gpus=a.gpus,
        procs_per_gpu=a.procs_per_gpu,
        do_sweep=not a.no_sweep,
        do_mitigation=not a.no_mitigation,
    )


if __name__ == "__main__":
    main()
