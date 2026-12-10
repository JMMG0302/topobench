# Decisions for the code release and re-run (December 2026)

1. **Re-run.** The affected descriptors are recomputed with code that follows
   Section 5.3, and all networks are retrained with 5 seeds (42-46). Table 2
   reports mean ± standard deviation of the re-runs. The original notebooks are
   archived in `notebooks/original/` as the record of the first runs.
2. **Descriptor corrections** (Section 5.3): conductive pixels 4-connected,
   non-conductive (holes) 8-connected, H0 checks all four neighbours.
   Recomputed: SV, PL, ECC, ECB, PI_IMG, PI_VEC (flattened PI_IMG image).
   ECB is recomputed too: the original was computed on the non-conductive
   phase; Section 5.3 states the conductive phase.
   The original descriptor code is kept in `descriptors/original/`.
3. **Data kept:** geometries (txt), images (png) and dissipation targets (HD)
   are not regenerated.
4. **Uniform training rule** for implementations A, B and C: up to 200 epochs,
   early stopping with patience 50 on validation MSE, best epoch kept
   (`configs/training.yaml`).
5. **Fixed split:** pooled 80/20 random split with seed 42 (as in the original
   notebooks and the reply letter; not stratified by family), the same for every
   run; indices saved to file.
6. **Everything stored per run:** weights, per-epoch losses, validation
   predictions, metrics, training time, hardware and library versions,
   config snapshot; plus a checksum list of every input file. Weights and
   predictions are deposited on Zenodo; the rest is in this repository.
7. **Licences:** MIT (code), CC BY 4.0 (data and weights).
8. **Image resizing per implementation:** structure images are resized to
   80 × 80 with nearest-neighbour interpolation in A and B and with bicubic
   interpolation in C, as in the original notebooks; each implementation has
   its own CNN-only model trained on its own images (Table S1).
