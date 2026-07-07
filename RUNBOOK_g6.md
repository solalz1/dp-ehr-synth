# Running the full 17-seed grid on a g6.24xlarge (or any big box)

The pipeline was parallelised so the **full grid as configured** (6 families ×
6 ε × 17 seeds, plus the mitigation experiment) runs in well under an hour on a
`g6.24xlarge` (96 vCPU, 4× NVIDIA L4, 384 GB) instead of ~1.5–2 days
sequentially. Nothing about the science changed — same seeds, ε grid, metrics,
accounting; only the orchestration is new (`scripts/run_grid.py`).

## Why it's fast

The ~1,000 cells `(family, ε, seed[, strategy])` are independent and resumable.
`run_grid.py` fans them across the whole machine:

* **CPU pool** (default `cores − gpu_workers` workers) runs the marginal
  families (`aim`, `mst`, `independent`) and — on *every* cell — the sklearn
  metric suite (fidelity's two 5-fold CV classifiers dominate). These are the
  real bottleneck and they parallelise across the 96 cores.
* **GPU pool** (default `gpus × 3` workers) runs the neural families
  (`dp_tvae`, `patectgan`) and the `dpsgd_direct` reference, each worker pinned
  to one GPU via `CUDA_VISIBLE_DEVICES`.
* Per-process math threads are pinned to 1 so the workers don't oversubscribe.

## 1. Environment

> **The repo's `requirements-dp.txt` is internally unsatisfiable** as written:
> `smartnoise-synth` hard-pins `opacus<0.15`, but `dp_tvae.py` needs the modern
> `opacus>=1.4` API. Install with the sequence below instead (modern opacus +
> `smartnoise-synth --no-deps`).

```bash
# Ubuntu 22.04 DLAMI / any box with NVIDIA driver + CUDA 12.x
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip

# core + GPU torch (Linux pip installs the CUDA build by default) + DP backends
pip install numpy scipy "pandas>=2.2" "scikit-learn>=1.4" "matplotlib>=3.8" \
            "PyYAML>=6.0" "pytest>=8.0" torch "opacus>=1.5,<1.7" \
            "mbi>=1.1.0,<2" "Faker>=17.0.0" "disjoint-set>=0.9.0,<0.10.0" \
            "smartnoise-sql>=1.0.10"
pip install --no-deps "smartnoise-synth==1.0.8"

# sanity: everything imports, GPUs visible
python -c "import torch, opacus, snsynth, mbi; print('torch cuda:', torch.cuda.is_available(), torch.cuda.device_count(), 'GPUs')"
pytest tests/ -q   # 13 pass; test_dpctgan_smoke fails by design (see Caveats)
```

## 2. Dataset

Download UCI dataset id 296 (`diabetic_data.csv`) and point the config at it:

```bash
# configs/uci_diabetes.yaml
data_path: "/abs/path/to/diabetic_data.csv"
```

## 3. GPU smoke check (30 s — do this first)

The parallel driver and all CPU code paths are verified end-to-end on real
data. The **CUDA path** (`dp_tvae`/`dpsgd` tensor transfers) is standard, guarded
torch but was written on a CPU-only box, so confirm it on the real GPUs before
the long run:

```bash
# 1 neural cell per GPU family, on the GPUs; should finish in seconds, status=ok
printf 'dataset: uci_diabetes\ndata_path: "%s"\noutput_dir: /tmp/gpucheck\nfamilies: [dp_tvae, patectgan]\nepsilons: [1]\nseeds: [0]\ntest_size: 0.3\ndownstream_model: gbm\neps_inf_proxy: 1000\nfocal_attribute: race\nfocal_group: AfricanAmerican\ngenerator_params: {dp_tvae: {epochs: 5}, patectgan: {synth_kwargs: {epochs: 5}}}\n' "$(grep -oP '(?<=data_path: ").*(?=")' configs/uci_diabetes.yaml)" > /tmp/gpucheck.yaml
python scripts/run_grid.py /tmp/gpucheck.yaml --no-mitigation
python - <<'PY'
import json, glob
for f in glob.glob('/tmp/gpucheck/runs/sweep__*.json'):
    d=json.load(open(f)); print(d['family'], d['epsilon_label'], d['status'])
PY
# expect: dp_tvae 1 ok  /  patectgan 1 ok . If either is 'error', read the
# traceback in the json before the full run.
```

## 4. Run the full grid

```bash
# auto-detects 96 cores + 4 GPUs
python scripts/run_grid.py configs/uci_diabetes.yaml

# or size explicitly
python scripts/run_grid.py configs/uci_diabetes.yaml \
    --cpu-workers 84 --gpus 4 --procs-per-gpu 3
```

This writes `results/uci_diabetes/{runs,scores,mitigation_runs}/…` and compacts
them to `results.csv` + `mitigation.csv`. It is **resumable**: re-running skips
completed cells, so a killed job continues where it stopped (result JSONs are
written atomically, so a kill can never leave a truncated cell behind). Failed
cells are recorded with `status=error` (a finding, not a crash); note that
resume also skips recorded-error cells — delete their JSONs to retry them.
The driver exits non-zero only if a cell CRASHED without writing a result
(e.g. a worker was OOM-killed); re-running resumes exactly those cells.

Watch progress / GPU use:
```bash
watch -n5 'ls results/uci_diabetes/runs | wc -l'    # cells done (of 613 sweep)
nvidia-smi                                          # 4 GPUs busy
```

## 5. Analyse

```bash
python scripts/run_analysis.py results/uci_diabetes
```

Produces `hypotheses/hypotheses_verdicts.txt` (H1–H4, one H4 verdict per
mitigation budget), all figures, the separability CSV, and
`ranking/best_model.txt`. Pseudo-families (`trtr`, `dpsgd_direct`) are
reference rows and are excluded from H1/H3 and the generator ranking.

**Budget ~2–3 h wall-clock for this step**: the paired test-set bootstrap for
Robin Hood / Matthew (`rhm_paired.py`) is single-threaded and was measured at
~5 min per (family, ε) cell at the full grid shape (2,000 replicates × 34
score vectors × ~21k-row test set), ≈ 25 cells. It prints nothing while
working — it is not hung.

## Expected wall-clock

Most of the grid clears in **30–60 min**; the tail is **`aim` at ε=inf
(proxy 1000)**, measured at **>35 min per cell on a laptop** for a 2.7k-row
subset — and AIM's cost is dominated by PGM inference (up to 16×21 = 336
budget-adaptive rounds of jax mirror descent), which does not shrink with a
single pinned core and barely depends on data size. Budget **1–3 h wall** for
the 17 aim@inf cells (they run concurrently, so wall ≈ one cell). jax is
CPU-only here: the L4s do not accelerate aim/mst. `patectgan` at ε=inf is the
GPU-side tail (~10⁴ PATE accountant iterations vs ~10–80 at the finite ε's);
expect minutes per cell on an L4. Everything else — the other sweep cells,
mitigation, the sklearn metric suite — is spread across the 96 cores.

If the aim@inf tail is unacceptable, lowering `eps_inf_proxy` (e.g. to 100 —
Laplace scale 1e-2, still negligible against ~49k-row marginal counts) shrinks
AIM's round budget sharply; that is a further deviation from the 1e6
convention and must be noted in the thesis alongside the existing 1000 note.

## Reproducibility & CPU-only option

CPU families (`aim`, `mst`, `independent`) are **bit-identical** to a sequential
run (verified). The neural families run on GPU, which uses a different RNG
stream than CPU, so their per-seed samples differ from a CPU run — both are
valid draws at the identical `(ε, δ)`, and the sweep reports distributions over
17 seeds. For a fully bit-reproducible (but slower) run:

```bash
python scripts/run_grid.py configs/uci_diabetes.yaml --gpu-workers 0
```

## Caveats (see also the report handed back)

* **`dpctgan` does not run.** smartnoise's `dpctgan` uses the 2021-era opacus
  `PrivacyEngine.attach()` API, incompatible with the modern opacus `dp_tvae`
  requires; its cells record `status=error`. The GAN class is still represented
  by `patectgan`. Test `test_dpctgan_smoke` fails for this reason.
* **ε=inf proxy lowered to 1000.** The installed OpenDP overflows (`inf_exp`)
  at the thesis's `EPS_INF_PROXY = 1e6` for the marginal families (`aim`/`mst`),
  which would kill their ε=inf run — i.e. the RH/M baseline for those families.
  The code default stays 1e6; `configs/uci_diabetes.yaml` now sets
  `eps_inf_proxy: 1000` (a new, optional config key). 1000 is far below the
  overflow threshold (verified: 1e6 and 1e5 overflow, 1e4 and 1000 are fine),
  still non-private (Laplace scale ~1e-3, negligible over ~49k rows), and keeps
  AIM's budget-adaptive round count tractable. This is a deviation from the
  documented 1e6 convention — note it in the thesis. To change it, edit that
  key; exact-inf families (`independent`, `dp_tvae`) are unaffected.
* **`conditional` mitigation uses public continuous bounds.** snsynth infers
  continuous-column bounds privately from `preprocessor_eps`; its
  `approx_bounds` needs a power-of-two histogram bin holding ≳ 11/ε_col
  records. At ε=1 that is ~1,000 records per column against per-race-group
  training sets of 347–1,347 rows, so every per-group `aim` fit of the
  `conditional` strategy would fail with "could not find bounds"
  (P≈1.0, computed from the real data) and the whole H4-aim arm would come
  back `status=error`. The per-group fits therefore receive explicit bounds
  from the *pooled* training split, treated as public — the same
  simplification `independent` and `dp_tvae` already make — and spend no
  inference budget; each run's `accounting` string records this. The SWEEP
  fits are unchanged (private inference on the full 49k-row split is safe
  there: failure probability < 1e-90 at every configured ε).
* **AIM at ε=inf(→1000) is the wall-clock tail, and it runs on CPU.** AIM's
  round count is bounded (16 × 21 columns = 336 rounds), each round a jax
  mirror-descent solve; the installed jaxlib is the CPU wheel, so the L4s do
  not accelerate aim/mst. Expect the 17 aim@inf cells (running concurrently)
  to finish long after the rest of the sweep.
* **`dpgan` is not in the UCI config**, but if you add it: it fails at fit
  with the same 2021-era opacus incompatibility as `dpctgan`
  (recorded as `status=error`, the documented behaviour).
