# Original notebooks (archived, unchanged)

These are the notebooks exactly as they were run for the first submission,
with their saved outputs. They are kept as the record of the original runs and
are **not** used by the scripts in this repository. Paths inside them point to
the authors' machine; the only edit is that the Windows user name in those
paths was replaced by `USER`.

| Notebook | Stage | Notes |
|---|---|---|
| Data_explosive, Data_islands, Data_solids, Data_max, Data_optimal | Geometry generation | All write the same `microstructure_tools.py`. Data_solids writes two versions of its generator; the first one produced the dataset. |
| PI_vecinvolved_in_max_gen | Geometry generation | Identical to Data_optimal; PI_VEC vectors are written during generation. |
| PI_IMG | Descriptor: persistence image (2 × 32 × 32) | |
| PL_vectorization | Descriptor: persistence landscape | Version on disk writes 800 values; training used 400. |
| Simple_Vectorization_vect | Descriptor: simple vectorization (40) | |
| ECC_vectorization | Descriptor: Euler characteristic | Writes a 161-value variant that was not used in training. |
| ECB_vectorization | Descriptor: Euler characteristic bands | k ∈ {2, 4, 5, 8, 10, 16, 20, 40, 80}. |
| Network_Simple_Vectorization, Network_ECC, Network_PL | Networks, implementation A | |
| Network_PI_vec, Network_ECB | Networks, implementation B | |
| Network_ECB_k2_copy | Networks, implementation B | Identical copy of Network_ECB. |
| Network_ECB_k4 | Networks, implementation B | ECB with k = 4. |
| Network_PI_IMG | Networks, implementation C | |
