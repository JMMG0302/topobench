# Stage 3 - Networks (Table 2, Table S1)

**Code:** `src/topobench/networks/` (`models_a.py`, `models_b.py`, `models_c.py`,
`data.py`, `train.py`), `scripts/03_build_dataset.py`, `scripts/04_train.py`,
`configs/training.yaml`.

## Implementations (architectures unchanged from the notebooks)

| | Descriptors | Notebooks | Architecture check |
|---|---|---|---|
| A | SV, ECC, PL | Network_Simple_Vectorization, _ECC, _PL | parameter counts of all 18 models equal to the notebook outputs |
| B | PI_VEC, ECB | Network_PI_vec, Network_ECB | the saved weights of the original ECB k = 4 run load into the rebuilt models with identical layer names and shapes |
| C | PI_IMG | Network_PI_IMG | code copied verbatim |

Models: `cnn` (image only; the CNN baseline), `tda` (descriptor only; "PI-only"
in C), `hybrid`, `pcnn`, `pinet`, `topocnn` (TOPO in Table 2).

## Training protocol (re-run)

* 80/20 random split of the pooled 56,000 samples, seed 42, identical for every
  run (`results/split/split_seed42.npz`), exactly as in the original notebooks
  and as described in the reply to Reviewer 2, Comment 5 (not stratified by
  family). Sample order: data folders in `paths.yaml` order, sample numbers
  sorted as strings, as in the notebooks, so the validation samples are the
  same as in the original runs. Resulting validation share per folder:

  | Folder | Total | Train | Validation | Validation % |
  |---|---|---|---|---|
  | explosive | 10,000 | 7,955 | 2,045 | 20.45 |
  | islands | 10,000 | 8,005 | 1,995 | 19.95 |
  | max | 10,000 | 8,035 | 1,965 | 19.65 |
  | solids | 10,000 | 7,983 | 2,017 | 20.17 |
  | optimal | 10,000 | 8,041 | 1,959 | 19.59 |
  | ave_1 | 2,000 | 1,598 | 402 | 20.10 |
  | ave_2 | 2,000 | 1,601 | 399 | 19.95 |
  | ave_3 | 2,000 | 1,582 | 418 | 20.90 |
  | all | 56,000 | 44,800 | 11,200 | 20.00 |
* Adam, MSE, batch 64; up to 200 epochs, early stopping after 50 epochs without
  an improvement > 1e-4 of the validation MSE; the best-epoch weights are kept.
* Per implementation (as in the notebooks): A lr 1e-3; B lr 1e-3, weight decay
  1e-4, alpha lr 5e-4 (HYBRID), gradient clipping 5.0; C lr 1e-3.
* Descriptors: StandardScaler fit on the training rows (A, B); persistence
  images used as they are (C).
* Images: PNG -> grayscale -> 80 x 80, divided by 255. A and B use
  nearest-neighbour resampling; C uses bicubic (Pillow's default), as in its
  original notebook. Both versions are stored in `data_derived/dataset.npz`
  (`img_nearest`, `img_bicubic`) and selected with `image_resize` in
  `configs/training.yaml`. The persistence images of C are computed directly at
  2 x 32 x 32 and are not resized.
* Five seeds (42-46). The CNN-only model does not see the descriptor, so it is
  trained once per implementation and seed.
* All data on the GPU, batches drawn with a seeded generator, cuDNN in
  deterministic mode: the same seed gives the same learning curve on the same
  machine and software (checked).

Runs per seed: 3 CNN (A, B, C) + 6 descriptors x 5 models = 33; 165 runs for 5 seeds.
Each implementation has its own CNN-only model, trained on the same images as
its fusion models.

## Outputs of every run

`results/runs/<impl>/<DESCRIPTOR or CNN>/<model>/seed_<s>/`

| File | Content |
|---|---|
| `weights.pt` | best-epoch weights and biases (on Zenodo, not on GitHub) |
| `history.csv` | per epoch: train MSE, validation MSE, seconds, alpha (HYBRID) |
| `predictions.csv` | every validation sample: data folder, sample number, true and predicted dissipation (on Zenodo, not on GitHub) |
| `metrics.json` | R2 and RMSE (train, validation), best epoch, epochs run, parameters, training time, mean epoch time, GPU, library versions, all settings, data provenance |

Finished runs are skipped when the command is repeated, so training can be
stopped and resumed.

While training, `results/runs/<impl>/_session.json` (job list, start time) and
`_progress.json` (current run, rewritten every epoch) are written.
`python scripts\04_train.py --impl C --monitor` (or, separately,
`python scripts\monitor_training.py --impl C`) opens a window that refreshes every
30 s: time per finished run, the validation curve of the current run, elapsed
time, remaining time and estimated finish; the figure is also saved to
`results/progress_<impl>.png`. These progress files are not part of the release.

## Results figure and table

`python scripts\05_plot_results.py` reads every `metrics.json` and writes
`results/figures/results_r2.png|pdf` (Fig. S1; `--metric rmse` for RMSE) and
`results/tables/results_summary.csv` (Table 2 layout: R2 and RMSE, mean ± std
over the five seeds).

## Changes with respect to the original notebooks

* Uniform stopping rule (A: 200 fixed epochs, last epoch kept; B: up to 1000;
  C: 50 fixed) -> up to 200, patience 50, best epoch kept, for all.
* Each model trained in its own run and re-seeded (the notebooks trained the
  six models one after another from one random stream).
* Validation/evaluation in batches of 1024 instead of 64 (no effect on the
  result: models are in evaluation mode).
* Descriptors from the corrected Stage 2 archives.
* C: own CNN-only model on the same bicubic images.
