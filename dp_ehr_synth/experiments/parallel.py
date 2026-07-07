"""Parallel grid runner: the same sweep + mitigation cells as the sequential
scripts, dispatched across a whole machine.

Why this exists
---------------
Every (family, epsilon, seed) sweep cell and every (family, epsilon, seed,
strategy) mitigation cell is INDEPENDENT: each writes its own JSON, is
resumable (existing ids are skipped), and shares only the read-only fixed
train/test split (SPLIT_SEED). The sequential runners walk them in a triple
for-loop; this module fans the identical per-cell functions out over a process
pool so a 96-vCPU + multi-GPU box finishes the full 17-seed grid in ~an hour
instead of ~1.5-2 days.

Nothing here changes the science:
* CPU families (aim, mst, independent) run the exact same code path and, because
  each cell is deterministically seeded on a fixed split, produce bit-identical
  results to the sequential runner regardless of execution order.
* Neural families (dp_tvae, patectgan, dpctgan) and the dpsgd_direct reference
  run on a GPU when one is visible to the worker; GPU execution uses a different
  RNG stream than CPU, so per-seed samples differ from a CPU run (both are valid
  draws at the identical (eps, delta) — the sweep reports distributions over
  seeds). Pass ``--gpu-workers 0`` for the bit-reproducible CPU path.

Design
------
* Two process pools. A GPU pool (neural cells) whose workers each pin one
  CUDA device via CUDA_VISIBLE_DEVICES, and a CPU pool (marginal cells + all the
  sklearn metric suites) with GPUs hidden. When no GPU is present the GPU cells
  fold into the CPU pool.
* Each worker loads the dataset + split ONCE in its initializer and reuses it.
* torch is never imported in the parent process, so fork + CUDA coexist safely.
* Per-process math threads are pinned to 1 (set in scripts/run_grid.py before
  numpy loads) so 96 single-threaded workers don't oversubscribe the cores.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os

# Pin math + JAX/XLA threads to 1 per worker (jax, used by mbi -> aim/mst,
# ignores OMP_NUM_THREADS). Defensive: scripts/run_grid.py also sets these
# before numpy loads. Must be set before numpy/jax import in each worker.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
)
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

NEURAL_FAMILIES = {"dp_tvae", "patectgan", "dpctgan", "dpgan"}
DEFAULT_PROCS_PER_GPU = 3

# Per-worker state, populated once by _init_worker and reused across tasks.
_S: dict = {}


# --------------------------------------------------------------------------- #
# Worker setup + tasks
# --------------------------------------------------------------------------- #
def _init_worker(cfg_path: str, gpu_queue) -> None:
    """Initialise a pool worker: claim a GPU (if this is a GPU worker), then
    load the dataset + fixed split into module globals."""
    if gpu_queue is not None:
        gid = None
        try:
            # The queue is pre-filled with exactly one id per worker; a short
            # blocking get tolerates slow Manager startup.
            gid = gpu_queue.get(timeout=60)
        except Exception:
            gid = None
        if gid is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gid)
        else:
            # Never leave the mask unset: an unclaimed worker would see every
            # GPU and land on device 0 alongside its owners.
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            print("[grid] WARNING: GPU worker failed to claim a device id; "
                  "running this worker on CPU", flush=True)
        import torch  # noqa: F401  (imported AFTER CUDA_VISIBLE_DEVICES is set)

        torch.set_num_threads(1)
        _S["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        # Hide GPUs from CPU workers so any stray torch call stays on CPU.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        _S["device"] = "cpu"

    from ..config import ExperimentConfig, default_delta
    from ..data.base import load_dataset
    from .run_sweep import SPLIT_SEED

    cfg = ExperimentConfig.from_yaml(cfg_path)
    bundle = load_dataset(cfg.dataset, data_path=cfg.data_path)
    train, test = bundle.split(cfg.test_size, SPLIT_SEED)
    _S.update(
        cfg=cfg, bundle=bundle, train=train, test=test,
        out=Path(cfg.output_dir),
        scores_dir=Path(cfg.output_dir) / "scores",
        attr=cfg.focal_attribute or next(iter(bundle.protected)),
    )
    _S["focal"] = cfg.focal_group or bundle.protected[_S["attr"]]
    _S["delta"] = cfg.delta if cfg.delta is not None else default_delta(len(train))
    _S["n_synth"] = cfg.n_synth or len(train)


def _write(path: Path, row: dict) -> None:
    # Atomic: a worker killed mid-write (OOM, Ctrl-C) must not leave a
    # truncated JSON behind — resume treats any existing file as a finished
    # cell and collect_runs() would crash parsing it.
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(row, indent=1, default=str))
    os.replace(tmp, path)


def _task_sweep(family, eps, seed):
    from .run_sweep import _run_id, run_single

    cfg, bundle = _S["cfg"], _S["bundle"]
    rid = _run_id(bundle.name, family, cfg.epsilon_label(eps), seed)
    path = _S["out"] / "runs" / f"{rid}.json"
    if path.exists():
        return rid, "skip"
    row = run_single(
        cfg, bundle, _S["train"], _S["test"], family, eps, seed,
        scores_dir=_S["scores_dir"], run_id=rid,
    )
    _write(path, row)
    return rid, row["status"]


def _task_trtr():
    from .run_sweep import trtr_row

    cfg, bundle = _S["cfg"], _S["bundle"]
    path = _S["out"] / "runs" / f"reference_trtr__{bundle.name}.json"
    # The sequential runner stores trtr + all dpsgd rows in one
    # reference__<name>.json; honour it so mixing runners in one output dir
    # cannot duplicate reference rows in results.csv.
    legacy = _S["out"] / "runs" / f"reference__{bundle.name}.json"
    if path.exists() or legacy.exists():
        return "trtr", "skip"
    row = trtr_row(cfg, bundle, _S["train"], _S["test"])
    _write(path, row)
    return "trtr", row["status"]


def _task_dpsgd(eps, seed):
    from .run_sweep import dpsgd_row

    cfg, bundle = _S["cfg"], _S["bundle"]
    rid = f"reference_dpsgd__{bundle.name}__eps{cfg.epsilon_label(eps)}__seed{seed}"
    path = _S["out"] / "runs" / f"{rid}.json"
    legacy = _S["out"] / "runs" / f"reference__{bundle.name}.json"
    if path.exists() or legacy.exists():
        return rid, "skip"
    row = dpsgd_row(cfg, bundle, _S["train"], _S["test"], eps, seed)
    _write(path, row)
    return rid, row["status"]


def _task_mitig(family, eps, seed, strat):
    from .run_mitigation import mitigation_row, mitigation_run_id

    cfg, bundle = _S["cfg"], _S["bundle"]
    rid = mitigation_run_id(bundle.name, family, cfg.epsilon_label(eps), seed, strat)
    path = _S["out"] / "mitigation_runs" / f"{rid}.json"
    if path.exists():
        return rid, "skip"
    row = mitigation_row(
        cfg, bundle, _S["train"], _S["test"], _S["attr"], _S["focal"],
        _S["delta"], _S["n_synth"], cfg.mitigation.get("target_share"),
        family, eps, seed, strat,
    )
    _write(path, row)
    return rid, row["status"]


def _run_task(task):
    kind = task[0]
    if kind == "sweep":
        return _task_sweep(*task[1:])
    if kind == "dpsgd":
        return _task_dpsgd(*task[1:])
    if kind == "mitig":
        return _task_mitig(*task[1:])
    if kind == "trtr":
        return _task_trtr()
    raise ValueError(f"unknown task {task!r}")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def detect_gpus() -> int:
    """Count NVIDIA GPUs without importing torch (keeps the parent fork-safe)."""
    if not shutil.which("nvidia-smi"):
        return 0
    try:
        out = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15
        )
        return sum(1 for ln in out.stdout.splitlines() if ln.strip().startswith("GPU "))
    except Exception:
        return 0


def _write_test_meta(cfg, bundle, train, test, out: Path) -> None:
    import numpy as np

    scores_dir = out / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    attr = cfg.focal_attribute or next(iter(bundle.protected))
    focal = cfg.focal_group or bundle.protected[attr]
    np.savez(
        scores_dir / "_test_meta.npz",
        y_true=test[bundle.target].to_numpy().astype(np.int8),
        focal_mask=(test[attr].astype(str) == str(focal)).to_numpy(),
    )


def _build_tasks(cfg, do_sweep, do_mitigation):
    import math

    from ..config import parse_epsilon

    cpu_tasks, gpu_tasks = [], []
    if do_sweep:
        cpu_tasks.append(("trtr",))
        for eps in cfg.epsilons:
            for seed in cfg.seeds:
                gpu_tasks.append(("dpsgd", eps, seed))  # torch -> GPU pool
        for fam in cfg.families:
            pool = gpu_tasks if fam in NEURAL_FAMILIES else cpu_tasks
            for eps in cfg.epsilons:
                for seed in cfg.seeds:
                    pool.append(("sweep", fam, eps, seed))
    if do_mitigation:
        mit = cfg.mitigation
        fams = mit.get("families", cfg.families)
        eps_list = [e for e in cfg.epsilons if not math.isinf(e)]
        # mitigation epsilons come from raw YAML: parse so a string "inf"
        # cannot reach math.isinf/epsilon_label as a str (labels are
        # unchanged: parse_epsilon(1) -> 1.0 -> "1").
        eps_list = [parse_epsilon(e) for e in mit.get("epsilons", eps_list)]
        strats = mit.get("strategies",
                         ["baseline", "oversample", "conditional", "rebalance"])
        for fam in fams:
            pool = gpu_tasks if fam in NEURAL_FAMILIES else cpu_tasks
            for eps in eps_list:
                for seed in cfg.seeds:
                    for strat in strats:
                        pool.append(("mitig", fam, eps, seed, strat))
    return cpu_tasks, gpu_tasks


def run_grid(
    cfg_path: str,
    *,
    cpu_workers: int | None = None,
    gpu_workers: int | None = None,
    n_gpus: int | None = None,
    procs_per_gpu: int = DEFAULT_PROCS_PER_GPU,
    do_sweep: bool = True,
    do_mitigation: bool = True,
) -> Path:
    from ..config import ExperimentConfig
    from ..data.base import load_dataset
    from .run_sweep import SPLIT_SEED

    cfg = ExperimentConfig.from_yaml(cfg_path)
    out = Path(cfg.output_dir)
    for sub in ("runs", "scores", "mitigation_runs"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    if n_gpus is None:
        n_gpus = detect_gpus()
    total_cores = os.cpu_count() or 8
    if gpu_workers is None:
        gpu_workers = n_gpus * procs_per_gpu if n_gpus > 0 else 0
    if cpu_workers is None:
        cpu_workers = max(1, total_cores - gpu_workers)

    # persist the fixed test set's labels + focal mask once (paired RH/M needs it)
    bundle = load_dataset(cfg.dataset, data_path=cfg.data_path)
    train, test = bundle.split(cfg.test_size, SPLIT_SEED)
    _write_test_meta(cfg, bundle, train, test, out)

    cpu_tasks, gpu_tasks = _build_tasks(cfg, do_sweep, do_mitigation)
    if gpu_workers == 0:  # no GPU: everything on CPU
        cpu_tasks += gpu_tasks
        gpu_tasks = []

    print(
        f"[grid] cores={total_cores} gpus={n_gpus} "
        f"cpu_workers={cpu_workers} gpu_workers={gpu_workers} | "
        f"cpu_tasks={len(cpu_tasks)} gpu_tasks={len(gpu_tasks)}",
        flush=True,
    )

    ctx = mp.get_context("fork" if sys.platform != "darwin" else "spawn")
    futures = []
    execs = []
    manager = None
    crashes = 0
    aborted = True  # cleared on normal loop completion
    try:
        if gpu_tasks and gpu_workers > 0:
            manager = ctx.Manager()
            gpu_q = manager.Queue()
            for i in range(gpu_workers):
                gpu_q.put(i % max(n_gpus, 1))
            gexec = ProcessPoolExecutor(
                max_workers=gpu_workers, mp_context=ctx,
                initializer=_init_worker, initargs=(cfg_path, gpu_q),
            )
            execs.append(gexec)
            futures += [gexec.submit(_run_task, t) for t in gpu_tasks]

        cexec = ProcessPoolExecutor(
            max_workers=cpu_workers, mp_context=ctx,
            initializer=_init_worker, initargs=(cfg_path, None),
        )
        execs.append(cexec)
        futures += [cexec.submit(_run_task, t) for t in cpu_tasks]

        total = len(futures)
        done = errors = 0
        for fut in as_completed(futures):
            done += 1
            try:
                rid, status = fut.result()
            except Exception as e:  # unexpected (task-level errors are captured)
                rid, status = "?", f"CRASH:{type(e).__name__}:{str(e)[:80]}"
                crashes += 1
            if status not in ("ok", "skip"):
                errors += 1
                print(f"[{done}/{total}] {rid} -> {status}", flush=True)
            elif done % 25 == 0 or done == total:
                print(f"[{done}/{total}] ... (last: {rid} {status})", flush=True)
        aborted = False
    finally:
        for e in execs:
            # On abnormal exit (Ctrl-C, driver exception) drop the queued
            # tasks instead of draining hours of work; completed cells are on
            # disk and the run is resumable.
            e.shutdown(wait=True, cancel_futures=aborted)
        if manager is not None:
            manager.shutdown()

    # compact per-cell JSONs into the CSVs the analysis reads
    from .run_mitigation import collect_mitigation
    from .run_sweep import collect_runs

    collect_runs(out)
    if do_mitigation:
        collect_mitigation(out)
    print(f"[grid] done: {done} cells ({errors} non-ok, {crashes} crashed). "
          f"Wrote {out}/results.csv"
          + (" + mitigation.csv" if do_mitigation else ""), flush=True)
    if crashes:
        # A crash means a cell produced NO json (worker died / pool broke):
        # unlike recorded status=error rows these cells are missing from the
        # CSVs. Exit non-zero so automation notices; re-running resumes them.
        raise SystemExit(
            f"[grid] {crashes} cell(s) crashed without a result; re-run to "
            "resume them."
        )
    return out
