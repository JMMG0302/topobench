# From Persistence Diagrams to Convolutional Features

[![DOI](https://zenodo.org/badge/github/1491589581.svg)](https://doi.org/10.5281/zenodo.25068487)

Code for the article *"From Persistence Diagrams to Convolutional Features: A
Review and Benchmark of Topological Vectorization and Fusion Strategies in
Image-Based Learning"*, J. M. Mogollon-Gonzalez and J. M. Restrepo-Flórez,
University of Florida.

The repository contains the complete pipeline of the benchmark: generation of
the 80 × 80 two-phase geometries, computation of the topological descriptors,
training of the networks (five seeds per configuration) and the scripts that
produce the results table and figures of the article.

## Pipeline

1. **Geometry generation**: 80 × 80 binary layouts, conductive volume fraction
   0.4 (five families: explosive, islands, solids, max, optimal; plus three
   "ave" sets); 56,000 samples in total.
2. **Physics**: dissipation of heat transport potential capacity, computed in
   COMSOL Multiphysics 6.4 (targets are part of the Zenodo dataset).
3. **Topological descriptors**: PI_IMG, PI_VEC, PL, SV, ECC, ECB (Section 4 and
   Section 5.3 of the article).
4. **Networks**: CNN, TDA, HYBRID, PCNN, PINET and TOPO for each descriptor,
   in three implementations (A: SV, ECC, PL; B: PI_VEC, ECB; C: PI_IMG),
   five training seeds each.

## Where each result of the article comes from

| Article | Produced by | Output |
|---|---|---|
| Dataset (Section 5.1) | `scripts/01_generate.py`, `configs/generation.yaml` | geometry sessions (Zenodo) |
| Connectivity and filtration (Section 5.3) | `src/topobench/descriptors/common.py`, `scripts/fig_connectivity_filtration.py` | `results/figures/connectivity_filtration.png` |
| Descriptors (Section 4, Section 5.3) | `scripts/02_compute_descriptors.py`, `scripts/verify_descriptors.py` | `data_derived/descriptors/*.npz` (Zenodo), `results/descriptors/*_log.json` |
| Train/validation split | `scripts/03_build_dataset.py` | `results/split/split_seed42.npz`, `results/split/validation_samples.csv` |
| Table 2 | `scripts/04_train.py`, `scripts/05_plot_results.py` | `results/runs/*/*/*/seed_*/metrics.json`, `results/tables/results_summary.csv` |
| Table S1 | `src/topobench/networks/models_a.py`, `models_b.py`, `models_c.py`, `configs/training.yaml` | `parameters` and `settings` in each `metrics.json` |
| Fig. S1 | `scripts/05_plot_results.py` | `results/figures/results_r2.png` (and `results_rmse.png`) |
| Computational cost | `results/descriptors/*_log.json`, `time` in each `metrics.json` | |

## Repository layout

```
configs/            paths.yaml (template of the machine paths; your copy: paths.local.yaml), generation.yaml, training.yaml
src/topobench/      shared code: generation, descriptors, networks (data, models, training)
scripts/            command-line entry points, one per stage
notebooks/original/ the original notebooks of the first submission, unchanged, with their outputs
docs/               details of each stage and the decisions taken for the release
results/            checks, descriptor logs, split, per-run metrics and learning curves, figures, tables
data_derived/       recomputed descriptors and image dataset (on Zenodo, not on GitHub)
```

## Quick start

```
conda env create -f environment.yml
conda activate topobench
copy configs\paths.yaml configs\paths.local.yaml
# edit configs\paths.local.yaml so it points to your copy of the dataset
python scripts\check_environment.py
```

## Stage 1 - Geometry generation

The released geometries are used as they are. To regenerate a family exactly,
or to check that the code reproduces the released files:

```
python scripts\01_generate.py --family islands
python scripts\verify_generation.py
```

Details, seeds and changes with respect to the notebooks: `docs/generation.md`.

## Stage 2 - Topological descriptors

Vertex-based cubical complex on the Manhattan-distance filtration: conductive
phase 4-connected, holes 8-connected, χ = V − E_h − E_v + F (Section 5.3). The
code of the first submission is kept in `src/topobench/descriptors/original/`.

```
python scripts\02_compute_descriptors.py --descriptor all
python scripts\verify_descriptors.py --n 20
```

Details: `docs/descriptors.md`.

## Stage 3 - Networks

```
python scripts\03_build_dataset.py        (once: images, targets, split)
python scripts\04_train.py --smoke        (1-epoch test of all models)
python scripts\04_train.py                (A, B, C x 5 seeds; resumable)
```

Training protocol, outputs and changes: `docs/networks.md`.

## Stage 4 - Results

```
python scripts\05_plot_results.py              (Table 2 and Fig. S1, R2)
python scripts\05_plot_results.py --metric rmse
python scripts\fig_connectivity_filtration.py  (illustration of Section 5.3)
```

## Data and trained models

The geometries, images, dissipation targets, recomputed descriptors, the image
dataset and the trained weights and validation predictions of every run are
deposited on Zenodo: DOI [to be added]. Place `data_derived/` in the repository
folder and set the dataset paths in `configs/paths.local.yaml`.

## Licence

Code: MIT (`LICENSE`). Data and trained weights: CC BY 4.0 (`DATA_LICENSE.md`).

## Citation

If you use this code, please cite the article (see `CITATION.cff`). The code
is archived on Zenodo: version 1.0, DOI
[10.5281/zenodo.25068488](https://doi.org/10.5281/zenodo.25068488); all
versions, DOI [10.5281/zenodo.25068487](https://doi.org/10.5281/zenodo.25068487).
