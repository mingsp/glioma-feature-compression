# glioma-feature-compression

Code for the paper *High-Dimensional Feature Compression Using Feature Importance and Evolutionary Feature Discovery for Glioma Grading and Survival Prediction* (H. Chen, S. Ming, Y. Liu, B. Wang, R. Yang, X. Pan, X. S. Qi).

The method compresses a radiomic feature space in two steps. Features are ranked by importance and split at a cumulative-importance threshold θ into an important subset (IFS) and the remaining long tail (UIFS). A multi-objective genetic-programming algorithm (MEFC) then builds new features from the UIFS, and the IFS and the constructed features (CFS) together form the compressed space. MEFC optimizes accuracy and a Coverage objective, uses a C-Driven mutation operator, and adapts the crossover and mutation probabilities to the correlation among the terminal features.

All experiments use 5 × 5-fold nested cross-validation on BraTS 2020 (282 cases: 234 HGG, 48 LGG) for three tasks:

| Task | Description |
|---|---|
| `grading` | LGG vs HGG |
| `hgg_n1` | HGG survival, two equal-count groups, followed by survival-time regression |
| `hgg_n2` | HGG survival, four equal-count groups |

## Installation

Python 3.9 was used.

```bash
pip install -r requirements.txt
```

## Data

The scripts read two feature tables from `data/`, which are not part of this repository:

| File | Rows | Columns |
|---|---|---|
| `grading_lgg_hgg.csv` | 282 cases | `F2`–`F8327`, `CLASS` (0 = LGG, 1 = HGG) |
| `hgg_survival.csv` | 234 HGG cases | `F1`–`F8327`, `survival_days` |

`data/feature_dictionary.csv` maps each column code to the MRI sequence, tumor subregion, image filter, feature class and feature name (F1 is age, which is not available for LGG cases).

The features were extracted from the BraTS 2020 training data with PyRadiomics; the settings are in `configs/`. Cases without age or overall survival, censored cases and cases with a missing subregion label were excluded.

The outer folds are generated from the row order of these tables and fixed seeds (`src/data.py`), so the same tables give the same folds.

## Usage

Run the experiments (each fold is one job; finished jobs are skipped when a run is restarted):

```bash
python run.py --exp main --jobs 20       # proposed method and all baselines, 3 tasks
python run.py --exp ablation --jobs 20
python run.py --exp theta --jobs 20      # fixed values of θ
python run.py --exp ranking --jobs 20    # alternative importance rankings
python run.py --exp survival --jobs 20   # Cox, RSF, GBSA and survival SVM (needs the main results)
python run.py --exp hparam --jobs 20
python run.py --exp robust --jobs 20
```

`python run.py --exp all` runs all of them in this order. A quick check on one fold with three GP generations:

```bash
python run.py --exp main --tasks grading --repeats 1 --folds 0 --smoke
```

Aggregate the results and draw the figures:

```bash
python analyze.py
python -m tools.result_figures
python -m tools.interpretability
python -m tools.coverage_analysis
python -m tools.shap_analysis
```

## Outputs

Fold-level results are written to `results/<experiment>/<task>/<method>/r<repeat>_f<fold>.json`. They contain the test predictions, the metrics, θ, the IFS and the expression of every constructed feature.

| Paper | File |
|---|---|
| Tables 2 and 3, Table S2 | `results/tables/main_classification.csv` |
| Table 4 | `results/tables/survival_regression.csv` |
| Table 5, Fig. S2 | `results/tables/survival_models.csv`, `calibration_1y.*` |
| Table 6 | `results/tables/ranking_friedman_acc.csv`, `ranking_friedman_auroc.csv` |
| Table 7 | `results/tables/ablation.csv` |
| Table 8 | `results/tables/theta.csv`, `ranking.csv` |
| Table 9, Figs. 7 and 8 | `results/tables/interp_*.csv`, `results/figures/fig_*_composition.png` |
| Figs. 2, 6 and S3 | `results/figures/` |
| Figs. 9 and 10 | `results/shap/` |
| Tables S4 and S5 | `results/tables/stability.csv`, `hparam.csv`, `robustness.csv`, `cost.csv` |
| Section 5.6 | `results/tables/coverage_mechanism.csv` |

## Layout

```
run.py                 experiment launcher
analyze.py             tables from the fold-level results
src/data.py            data loading, outer folds, survival groups
src/ranking.py         importance ranking and θ partition
src/gp_core.py         MEFC and the GP baselines
src/pipeline.py        one fold of one method: partition, MEFC, baselines, survival models
src/evaluation.py      downstream classifiers, regressors and metrics
tools/                 figures, SHAP and feature analyses
configs/               PyRadiomics settings
```

## License

MIT
