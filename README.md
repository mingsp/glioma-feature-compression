# glioma-feature-compression

Code for the paper *High-Dimensional Feature Compression Using Feature Importance and Evolutionary Feature Discovery for Glioma Grading and Survival Prediction* (H. Chen, S. Ming, Y. Liu, B. Wang, R. Yang, X. Pan, X. S. Qi).

The method compresses a radiomic feature space in two steps:

1. Features are ranked by importance and split at a cumulative-importance threshold θ into an important subset (IFS) and the remaining features (UIFS).
2. A multi-objective genetic-programming algorithm (MEFC) builds new features from the UIFS. The IFS and the constructed features (CFS) together form the compressed space.

All experiments use 5 × 5-fold nested cross-validation. Every data-dependent step runs inside the outer training fold.

## Installation

Python 3.9 was used.

```bash
pip install -r requirements.txt
```

## Input

The scripts read the radiomic feature tables from `data/`, which is not part of this repository:

- `grading_lgg_hgg.csv`
- `hgg_survival.csv`

The PyRadiomics settings used for feature extraction are in `configs/`. The outer folds are generated from the row order of these tables and fixed seeds (`src/data.py`).

## Usage

Each fold is one job. Finished jobs are skipped when a run is restarted.

```bash
python run.py --exp main --jobs 20          # proposed method and all baselines
python run.py --exp ablation --jobs 20
python run.py --exp theta --jobs 20         # θ fixed at 0.1-0.9
python run.py --exp theta_surv --jobs 20    # θ fixed at 0.1-0.9, HGG tasks with survival prediction
python run.py --exp theta_local --jobs 20   # θ around the value selected in each training fold (needs main)
python run.py --exp ngroups --jobs 20       # n = 3
python run.py --exp ranking --jobs 20       # alternative importance rankings
python run.py --exp survival --jobs 20      # survival models (needs main)
python run.py --exp hparam --jobs 20
python run.py --exp robust --jobs 20
python tools/continual_sim.py --repeats 5 --jobs 5
```

`python run.py --exp all` runs all `run.py` experiments in this order. A quick check on one fold with three GP generations:

```bash
python run.py --exp main --tasks grading --repeats 1 --folds 0 --smoke
```

Tables from the fold-level results:

```bash
python analyze.py
python -m tools.theta_sensitivity
python -m tools.coverage_analysis
```

## Experiments and the paper

| Experiment | Paper |
|---|---|
| `main` | Tables 2–4 and 6, Section 5.7 |
| `ablation`, `ranking` | Table 7 |
| `survival` | Section 4.2.2 (survival models) |
| `ngroups` | Section 4.2.2 (n = 3) |
| `theta`, `theta_surv`, `theta_local` | Section 5.5 |
| `tools/continual_sim.py` | Section 5.6 |
| `tools/coverage_analysis.py` | Section 5.8 |

Fold-level results are written to `results/<experiment>/<task>/<method>/r<repeat>_f<fold>.json`. Each file holds the test predictions, the metrics, θ, the IFS and the expression of every constructed feature.

## Baselines

MTGP-SA (`src/fssagp.py`) was re-implemented from the description in Chen et al., Knowledge-Based Systems 319 (2025) 113643. M6GP uses the authors' package `m6gp`. The other genetic-programming baselines are in `src/gp_core.py`.

## Layout

```
run.py                 experiment launcher
analyze.py             tables from the fold-level results
src/data.py            data loading, outer folds, survival groups
src/ranking.py         importance ranking and θ partition
src/gp_core.py         MEFC and the GP baselines
src/fssagp.py          MTGP-SA baseline
src/pipeline.py        one fold of one method: partition, MEFC, baselines, survival models
src/evaluation.py      downstream classifiers, regressors and metrics
tools/                 continual-optimisation simulation, θ and Coverage analyses
configs/               PyRadiomics settings
```

## License

MIT
