# dp-ehr-synth

Experimental pipeline for the thesis *Differentially Private Synthetic Data
for Electronic Health Records*: the privacy–utility–fairness trilemma,
measured on MIMIC-IV and the UCI Diabetes 130-US hospitals dataset.

One run of the pipeline = fit a DP generator on the real training split at
budget ε, sample a synthetic dataset, then score it on four axes against
the same held-out real data every other run uses:

| Axis | Metrics |
|---|---|
| Utility (TSTR vs TRTR) | AUROC, AUPRC, F1, Brier, ECE |
| Fidelity | per-column TVD, standardised Wasserstein, association-matrix Δ, pMSE, detection AUC |
| Empirical privacy | distance-based MIA (attack AUC / advantage), DCR vs holdout benchmark, NNDR, exact-copy share |
| Fairness | per-group AUROC/recall/FPR, equalized-odds & demographic-parity differences, focal AUROC/recall gaps, representation ratio |

Aggregation adds bootstrap 95% CIs, paired Wilcoxon tests with
rank-biserial effect sizes (Holm-corrected), and the Robin Hood / Matthew
classification of each (family, ε) cell against the same family at ε=∞
(Ganev et al., 2022).

## Layout

```
dp_ehr_synth/
  config.py                 YAML config schema, ε/δ conventions
  data/                     toy | uci_diabetes | mimic_iv | mimic_demo loaders
  generators/               independent (pure numpy) | aim | mst | dpctgan |
                            patectgan | dpgan (smartnoise-synth) | dp_tvae (Opacus)
  models/dpsgd_classifier.py  directly-trained DP classifier (§6.4 comparison)
  metrics/                  utility | fidelity | privacy | fairness
  mitigation.py             oversample | conditional | rebalance (§6.5)
  experiments/              run_sweep | run_mitigation | aggregate
  plotting/                 figures (PDF) and LaTeX tables from CSVs only
configs/                    smoke | mimic_demo | uci_diabetes | default (MIMIC-IV)
scripts/                    thin CLI wrappers
tests/                      end-to-end smoke test + snsynth budget tripwire
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # core: runs smoke config fully
pip install -r requirements-dp.txt       # torch/opacus/smartnoise backends
pytest tests/ -q                         # smoke suite (core only)
pytest tests/test_snsynth_budget.py -q   # REQUIRED after installing -dp
```

The budget tripwire test verifies that smartnoise-synth carves the
preprocessor ε out of the total budget rather than adding it on top. Do
not run real sweeps until it passes on your pinned versions.

## Data acquisition

**Toy** — generated on the fly; smoke tests only, never for results.

**UCI Diabetes 130-US hospitals** (open) — download dataset id 296 from
the UCI ML Repository, unzip, point `configs/uci_diabetes.yaml:data_path`
at `diabetic_data.csv`.

**MIMIC-IV demo v2.2** (open, 100 patients) — download from PhysioNet
(project `mimic-iv-demo`), point `configs/mimic_demo.yaml:data_path` at the
root containing `hosp/` and `icu/`. Plumbing verification only; not
powered for inference.

**MIMIC-IV v3.1** (credentialed) — complete PhysioNet credentialing + the
CITI course, sign the DUA, then download (~7 GB compressed). Point
`configs/default.yaml:data_path` at the root containing `hosp/` and `icu/`.
Never commit any MIMIC-derived file; `results/` holds only aggregate
metrics.

## Running

```bash
# 1. end-to-end pipeline check (1–2 min, core deps only)
python scripts/run_sweep.py configs/smoke.yaml
python scripts/aggregate.py configs/smoke.yaml
python scripts/run_mitigation.py configs/smoke.yaml
python scripts/make_figures.py configs/smoke.yaml

# 2. open datasets
python scripts/run_sweep.py configs/mimic_demo.yaml
python scripts/run_sweep.py configs/uci_diabetes.yaml

# 3. primary experiment (credentialed MIMIC-IV; see compute notes)
python scripts/run_sweep.py configs/default.yaml
python scripts/aggregate.py configs/default.yaml
python scripts/run_mitigation.py configs/default.yaml
python scripts/make_figures.py configs/default.yaml
```

Runs are resumable: each (family, ε, seed) writes
`results/<exp>/runs/<run_id>.json` and existing ids are skipped, so a
killed sweep continues where it stopped. Failed runs are recorded with
`status=error` and the traceback — systematic failure at low ε is a
finding, not a bug to hide.

### Compute notes

The full grid in `default.yaml` is 6 families × 6 ε × 17 seeds = 612
generator fits plus metrics, and the GAN/VAE families dominate. Budget
roughly GPU-days, not hours, for MIMIC-IV at ~50k+ rows; the marginal
families (aim/mst) and `independent` are CPU-cheap. Practical order:
run `independent` + `aim` first (fast, anchors both ends of the fidelity
scale), then the neural families; trim seeds before trimming ε values if
compute is short, and say so in the thesis. `chartevents` streaming for
the vitals features takes tens of minutes on first cohort build; set
`include_vitals: false` in the loader call to iterate on the pipeline.

## Results schema

`results/<exp>/results.csv` — one row per run: identifiers (`dataset`,
`family`, `epsilon`, `seed`, `delta`), `accounting` (verbatim privacy
accounting statement of that run), `status`/`error`, and flat metric
columns prefixed `tstr_`, `fid_`, `priv_`, `fair_`, `group_<name>_`.
Pseudo-families: `trtr` (real-data ceiling) and `dpsgd_direct` (the §6.4
directly-trained DP classifier at matching (ε, δ)).

`summary.csv` — mean + bootstrap 95% CI per (family, ε).
`family_tests_*.csv` — paired Wilcoxon + effect sizes, Holm-corrected.
`robin_hood_matthew.csv` — Δ|focal gap| vs same-family ε=∞ with CI and label.
`figures/*.pdf`, `tables/*.tex` — rendered ONLY from these CSVs.

## Honest limitations (also stated in the thesis)

* **Diffusion family substituted.** No maintained DP tabular diffusion
  implementation met the pinning bar; the fifth slot is the plain DP-WGAN
  (`dpgan`), with diffusion discussed in Related Work. The protocol
  explicitly allows this substitution.
* **MIA is the distance-based baseline attack**, not a shadow-model
  attack. It lower-bounds leakage; the thesis reports it as such. The
  privacy module documents where a shadow-model attack would slot in for
  a focused subset of cells.
* **Public-bounds assumption.** Per-column bounds (independent baseline),
  transformer statistics (dp_tvae), and preprocessing metadata are treated
  as public — the standard simplification, flagged where it applies via
  each run's `accounting` string.
* **ε=∞ is proxied as ε=1e6** for smartnoise-synth backends (they cannot
  take ∞); exact/non-private paths are used where the code is ours.
* **Verification status of this build.** The core pipeline (data
  handling, independent generator, all four metric groups, mitigation,
  aggregation, figures, tables) is covered by `tests/test_smoke.py` and
  was executed end-to-end. The torch/snsynth generator wrappers are
  written against the pinned APIs but were **not executed** in the build
  environment (no torch there): run the smoke + tripwire tests locally
  after installing `requirements-dp.txt` before trusting sweep numbers.
