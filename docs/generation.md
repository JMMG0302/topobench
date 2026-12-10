# Stage 1 - Geometry generation

**Paper:** Section 5.1 (dataset), Fig. 15 (example geometries).
**Code:** `src/topobench/generation/`, `scripts/01_generate.py`, `configs/generation.yaml`.
**Not re-run:** the released geometries are used as they are; this code documents
how they were made and regenerates them exactly.

## Families

| Family | Module | Seed | Generated | Used | Method |
|---|---|---|---|---|---|
| explosive | `explosive.py` | 202 | 25,000 | 10,000 | Thresholded random field: 3 radial centres (blob / ring / shards) + multi-scale noise, morphological opening, threshold refinement |
| islands | `islands.py` | 101 | 25,000 | 10,000 | Separated circles, squares, triangles (min. gap 4 px, no overlap) |
| solids | `solids.py` | 303 | 10,000 | 10,000 | Overlapping shapes grown from 3 seed circles; a shape is kept only if it overlaps the structure |
| max | `max.py` | 777 | 10,000 | 10,000 | Topology-optimized base, rotation U(-45°, 45°), shift U(-8, 8) px, anchor band, phi adjustment, majority smoothing |
| optimal | `optimal.py` | 777 | 10,000 | 10,000 | As max + simulated annealing (pixel and block swaps) on a connectivity / percolation / diversity objective |
| ave_1 | `optimal.py` | 777 | 2,000 | 2,000 | Optimal generator on base explosive `1592_data.txt` |
| ave_2 | `optimal.py` | 777 | 2,000 | 2,000 | Optimal generator on base solids `9481_data.txt` |
| ave_3 | `optimal.py` | 777 | 2,000 | 2,000 | Optimal generator on base explosive `5372_data.txt` |

All families: 80 × 80 grid, target conductive fraction 0.40 (tolerance 0.01),
PNG at 200 dpi. Explosive and islands: 25,000 structures were generated and
10,000 of them simulated in COMSOL; training uses the samples that have a
dissipation value.

## The "ave" sessions

Notebook `ANN_Data_averation` (in `PAPER_1/Image_generation`) runs the optimal
generator with `--num 2000 --seed 777 --out resultados_ave`, but replaces the
topology-optimized base by another geometry. The notebook only keeps its last
edit (base `resultados_explosive/.../txt/7442_data.txt`, used for a fourth,
unused session `V_solidos_2026-03-09_20-48-12`). The bases of the three sessions
used in the article were identified with `scripts/find_ave_base.py`, which screens
all 50,001 geometries of the dataset and confirms the best match by exact
regeneration of samples 001-003 (`results/checks/ave_base_search.csv`):

| Session | Base geometry | Pixel difference of sample 001 to its rotated base | Regeneration |
|---|---|---|---|
| ave_1 (V_solidos_2026-03-05_10-09-21) | explosive `1592_data.txt` | 1.8 % (next best 29.5 %) | identical |
| ave_2 (V_solidos_2026-03-05_17-27-41) | solids `9481_data.txt` | 3.7 % (next best 13.3 %) | identical |
| ave_3 (V_solidos_2026-03-06_10-49-20) | explosive `5372_data.txt` | 9.5 % (next best 25.5 %) | identical |

All eight data folders can therefore be regenerated exactly with
`scripts/01_generate.py --family <name>`.

## Reproducibility

A master `numpy.random.SeedSequence(seed)` gives one child seed per structure;
duplicates and near-duplicates (Hamming ratio < 0.005) are redrawn. The
sequence is deterministic, so the same seed regenerates the same structures.

**Checked:** the refactored code regenerates the dataset files exactly
(`txt/NNN_data.txt`, identical after normalising Windows line endings) for
islands 001, 002, 500; explosive 001, 002; solids 001, 002; and, on the
training PC, samples 001-003 of all five families (`results/checks/generation_check.csv`).
Run `python scripts\verify_generation.py` to check all five families on the
training PC (max and optimal need `topo_base_file` in `configs/paths.yaml`).

**PNG images:** the geometry in each PNG is reproduced exactly, but the
anti-aliasing of the title text ("Estructura NNN", drawn above the structure)
depends on the matplotlib / FreeType version: regenerating with a different
version changes about 25 of the 6,400 pixels of the 80 × 80 CNN input, all in
the title. The released PNGs are the ones used for training.

## Changes with respect to the original notebooks

* One copy of `microstructure_tools.py` (now `tools.py`) instead of six.
* The five `batch_generate_structures_*.py` files were identical except for one
  import line; merged into `batch.py` with a `family` argument.
* `max` and `optimal` share five identical helper functions, now in `base_geometry.py`.
* `plt.cm.get_cmap(name, 2)` (removed in matplotlib 3.9) replaced by its exact
  equivalent `matplotlib.colormaps[name].resampled(2)`.
* Hard-coded path of `TopoData_processed.txt` moved to `configs/paths.yaml`.
* **Solids:** notebook Data_solids writes `randomiser_generator.py` twice. The
  *first* version (three random seed circles) reproduces the dataset; the second
  (one centred seed) does not. `solids.py` is the first version.
* `Data_optimal` and `PI_vecinvolved_in_max_gen` are the same notebook.
* Comments, docstrings and console messages translated to English. Text written
  into output files (PNG title, COMSOL model names, folder prefix `V_solidos`)
  is unchanged.

The original notebooks are in `notebooks/original/`.
