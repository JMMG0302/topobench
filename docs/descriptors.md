# Stage 2 - Topological descriptors

**Paper:** Section 4 (vectorization strategies), Section 5.3 (conventions).
**Code:** `src/topobench/descriptors/` (corrected, used for the re-run) and
`src/topobench/descriptors/original/` (first submission, kept for the record).
**Scripts:** `scripts/02_compute_descriptors.py`, `scripts/verify_descriptors.py`.

## Conventions (Section 5.3), as implemented

| Item | Implementation |
|---|---|
| Filtration | Sublevel sets of the Manhattan distance to the conductive material, `{d <= t}`, t = 0, 1, 2, ... (`scipy.ndimage.distance_transform_cdt`, taxicab) |
| Complex | Vertex-based cubical complex (`gudhi.CubicalComplex(vertices=d)`): pixels are vertices, edges join 4-adjacent pixels, squares fill 2 x 2 blocks |
| Connectivity | Conductive phase 4-connected, non-conductive phase (holes) 8-connected (follows from the vertex-based complex) |
| Boundary | Transparent: a non-conductive region touching the border is not a hole |
| Euler characteristic | Cell counts, chi = V - E_h - E_v + F (Eq. 25); consistent with the diagrams by chi(t) = beta0(t) - beta1(t), checked on every verified geometry |
| Essential class | The one infinite H0 bar (the whole domain) is left out of all vectorizations |

## Descriptors

| Name | Content | Size | Parameters |
|---|---|---|---|
| SV | 20 largest H0 + 20 largest H1 lifetimes, zero-padded | 40 | |
| PL | First K landscapes of H0 and H1, evaluated at T points covering filtration values 0-19.5 px in steps of 0.5 px (diagrams scaled x2, sampled at 0..T-1) | 400 | K = 5, T = 40 |
| ECC | chi(t) of `{d <= t}`, Eq. 25 | 80 | t = 0..79 |
| ECB | chi of the conductive phase in vertical and horizontal bands of k pixels, Eq. 25 | 4 x 80 / k | k = 2 reported (80 values) |
| PI_IMG | Persistence image, channels H0 and H1, used as a 2-channel image | 2 x 32 x 32 | (birth, persistence) in [0,10]^2, sigma = 1.5, weight = persistence, min. lifetime 0.3 (H0) / 0.2 (H1), each channel / max |
| PI_VEC | PI_IMG flattened, used as a vector | 2048 | |

PI_IMG and PI_VEC are now the same persistence images read in two ways (image
vs vector), so the comparison isolates the network's use of the information.

## Differences between the original and the corrected code

| Descriptor | Original (first submission) | Corrected |
|---|---|---|
| SV, PL | H0: a new pixel is joined only to its lower and right neighbours, so neighbours that entered earlier above/left are never merged (e.g. a 2 x 2 block stays as separate pieces; islands sample 001: 58 H0 bars instead of 7). H1: holes tracked level by level, 4-connected | Exact persistence on the vertex-based complex |
| PI_IMG | H0 correct (4 neighbours); H1 holes 4-connected | Same parameters, exact diagrams |
| ECC | chi(t) = 4-connected components - 4-connected holes (script not kept; rule reconstructed and verified) | Eq. 25 (4,8) |
| ECB | Computed on the **non-conductive** phase (image inverted) | Conductive phase, as stated in Section 5.3 |
| PI_VEC | GUDHI on the 0/1 pixel values (not the distance filtration), ranges global over each generation session, sigma = 0.01 | Flattened PI_IMG |
| PL size | Files on disk: 800 values (T = 80); networks trained on 400 | 400 values (T = 40) |

Relative change of the descriptor vectors (islands samples): SV ~0.8,
PL ~0.9, ECC ~0.5, ECB ~0.3, PI_IMG ~0.3 (relative L2 norm of the difference).
`scripts/verify_descriptors.py` reports these numbers for every data folder.

## PL window (decision, Dec 7)

T = 40 is kept, as in the article. T is the number of sampling points, not the
filtration parameter: with the x2 scaling the 40 points cover Manhattan
distances 0-19.5 px in steps of 0.5 px. The largest distance in the dataset is
32 px; 506 of the 56,000 geometries (0.9 %; mostly solids and ave_2) have bars
dying beyond 20 px, whose landscape tails are truncated (value at the last
sample ~1.9 on average, against typical peaks of ~12.5).
Source: `results/descriptors/PL_log.json`.

## Verification

* The **original** code reproduces the descriptor files of the first submission
  exactly (`simple/`, `PL/`, `ECC/`, `euler_mod/k_2/`, `PI_npy/`), so the record
  is complete.
* The **corrected** code passes the Euler-Poincare check (Eq. 25 vs diagrams).
* Recomputed files are re-checked against a fresh computation.

Result on the training PC (20 random geometries per data folder, 160 in total;
`results/checks/descriptor_summary.txt`): original code reproduces the
first-submission files 160/160 for every descriptor; Euler-Poincare check
160/160; recomputed archives 160/160 for every descriptor.

Measured computation time on the training PC (Intel, 24 cores, 23 worker
processes): SV 25 s, PL 22 s, ECC 13 s, ECB 7 s, PI_IMG 23 s for all 56,000
geometries; 3-10 ms of CPU time per geometry (under 10 min per descriptor on a
single core).

## How to run (training PC)

```
python scripts\02_compute_descriptors.py --descriptor all --limit 20    (quick test, ~1 min)
python scripts\02_compute_descriptors.py --descriptor all               (all 56,000 geometries)
python scripts\verify_descriptors.py --n 20
```

## Storage

One compressed archive per descriptor (instead of 56,000 small files each):

| File | Array `X` | Size (uncompressed) |
|---|---|---|
| `data_derived\descriptors\SV.npz` | 56,000 x 40 | 9 MB |
| `PL.npz` | 56,000 x 400 | 90 MB |
| `ECC.npz` | 56,000 x 80 | 18 MB |
| `ECB.npz` | 56,000 x 80 (k = 2) | 18 MB |
| `PI_IMG.npz` | 56,000 x 2 x 32 x 32 | 459 MB |
| PI_VEC | = PI_IMG reshaped to 56,000 x 2048 | - |

Each archive also stores `regime` and `id` for every row, so each row is tied to
its `txt/NNN_data.txt`, `png/NNN.png` and dissipation file. Values are float32;
this is lossless (SV, PL, ECC and ECB values are integers; the persistence images
were float32 originally) and checked when the archive is written. Read them with
`topobench.descriptors.store.load(name)`. The existing descriptor folders of the
dataset are not modified.

## Timing

Every run writes `results\descriptors\<DESCRIPTOR>_log.json` with the elapsed
time, number of worker processes, CPU time per geometry, an estimate of the
single-core time for 56,000 geometries, CPU model and library versions, plus the
SHA-256 of the archive. These numbers replace the estimate "about 2 h per
vectorization" in the computational-cost paragraph.
