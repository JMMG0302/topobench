"""Batch generation of one family of microstructures.

For each structure ``NNN`` the batch writes, inside a new session folder
``V_solidos_<date>_<time>``:

* ``txt/NNN_data.txt``                      x y v triplets (80 x 80 grid)
* ``png/NNN.png``                           image read by the CNN branch
* ``mesh/NNN_mesh.txt``                     COMSOL triangle mesh
* ``mesh_postprocessed/NNN_mesh_postprocessed.txt``  mesh after majority smoothing
* ``pi_vectors/NNN_pi_vec.txt``             original PI_VEC (GUDHI), optional

Reproducibility: a master ``numpy.random.SeedSequence(seed)`` is split into one
child seed per structure. Duplicates (identical hash) and near-duplicates
(Hamming ratio < ``min_hamming`` against up to ``ref_sample`` stored masks)
are rejected and re-drawn with a derived seed, up to ``retries`` times.

Originally ``batch_generate_structures_*.py``: the five files were identical
except for the generator they imported, so they are merged here and the
generator is chosen with ``family``. Code unchanged; console messages
translated. Text written into output files (PNG title, COMSOL model names,
folder names) is kept exactly as in the original files.
"""

import os
import time
import hashlib
from datetime import datetime
from collections import deque
from glob import glob
import numpy as np

from . import get_generator
from .tools import (
    save_grid_png, export_grid_to_comsol_mesh, postprocess_grid,
    load_structure_as_image,
    compute_persistence_diagrams_from_image,
    diagram_to_persistence_image,
    compute_global_birth_pers_ranges_for_dataset,
)


def _make_unique_timestamp_dir(base_dir, prefix="V_solidos"):
    """Create ``<base_dir>/<prefix>_<date>_<time>`` (waits 1 s if it exists)."""
    os.makedirs(base_dir, exist_ok=True)
    while True:
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = os.path.join(base_dir, f"{prefix}_{ts}")
        try:
            os.makedirs(path, exist_ok=False)
            return os.path.abspath(path)
        except FileExistsError:
            time.sleep(1.0)

def mask_hash(mask: np.ndarray) -> str:
    """Hash of a binary mask (detects exact duplicates)."""
    m8 = (mask.astype(np.uint8)).tobytes(order='C')
    return hashlib.blake2b(m8, digest_size=16).hexdigest()

def hamming_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of pixels that differ between two masks."""
    a8 = (a != 0).astype(np.uint8)
    b8 = (b != 0).astype(np.uint8)
    return float(np.mean(a8 ^ b8))

def _balanced_indices(n: int, k: int):
    """k indices spread evenly over range(n)."""
    if k >= n: return list(range(n))
    if k <= 1: return [0]
    return list(np.linspace(0, n - 1, num=k, dtype=int))

def _save_pi_vectors_for_session(
    txt_dir, out_dir, homology_dims=(0, 1), n_bins=(32, 32),
    sigma=0.01, min_persistence=0.0, round_decimals=6
):
    """Original PI_VEC: GUDHI persistence images (sublevel filtration of the
    0/1 pixel values) with birth/persistence ranges taken over the whole
    session, flattened to one row of 2 x 32 x 32 = 2048 values per structure.

    These files are part of the original pipeline. The PI_VEC used in the
    re-run is computed in ``topobench.descriptors`` (Manhattan-distance
    filtration, Section 5.3).
    """
    os.makedirs(out_dir, exist_ok=True)
    txt_paths = sorted(glob(os.path.join(txt_dir, "*_data.txt")))
    if len(txt_paths) == 0:
        print("No *_data.txt files found in:", txt_dir)
        return
    try:
        birth_range, pers_range = compute_global_birth_pers_ranges_for_dataset(
            txt_paths, max_dim=max(homology_dims),
            min_persistence=min_persistence, round_decimals=round_decimals
        )
    except ImportError as e:
        print("PI vectors not generated (GUDHI not available):", e)
        return

    print("Global PI ranges -> birth:", birth_range, " persistence:", pers_range)
    for path in txt_paths:
        base = os.path.basename(path)
        seq = base.split("_")[0]
        out_path = os.path.join(out_dir, f"{seq}_pi_vec.txt")
        img, _, _ = load_structure_as_image(path, round_decimals=round_decimals)
        dgms = compute_persistence_diagrams_from_image(
            img, max_dim=max(homology_dims), min_persistence=min_persistence
        )
        chans = []
        for dim in homology_dims:
            pi = diagram_to_persistence_image(
                dgms[dim], birth_range, pers_range,
                n_bins=n_bins, sigma=sigma, weight="linear"
            )
            chans.append(pi)
        vec = np.stack(chans, axis=0).reshape(-1)
        np.savetxt(out_path, vec[None, :], fmt="%.6g", delimiter=" ")
        print(f"[{seq}] PI-vector -> {out_path}")

def run_batch(family, num_structures=5, N=80, phi_target=0.40, phi_tol=0.01, K_max=25,
              shape_prob_alpha=(1.0, 1.0, 1.0), random_seed=None, output_root=".",
              png_dpi=150, post_radius=1, post_pthr=0.6, post_iters=3,
              sleep_between=0.0, unique=True, retries=30, min_hamming=0.005,
              ref_cap=200, ref_sample=50, save_pi_vectors=True,
              homology_dims=(0, 1), n_bins=(32, 32), pi_sigma=0.01,
              pi_min_pers=0.0, pi_round_dec=6):
    """Generate ``num_structures`` structures of one ``family`` (see
    ``topobench.generation.FAMILIES``). Returns the session folder."""
    GeneratorConfig, StructuredGeometryGenerator = get_generator(family)

    session_dir = _make_unique_timestamp_dir(output_root, prefix="V_solidos")
    txt_dir = os.path.join(session_dir, "txt")
    png_dir = os.path.join(session_dir, "png")
    mesh_dir = os.path.join(session_dir, "mesh")
    mesh_post_dir = os.path.join(session_dir, "mesh_postprocessed")
    for d in (txt_dir, png_dir, mesh_dir, mesh_post_dir):
        os.makedirs(d, exist_ok=True)

    print("Output session:", session_dir)
    print("Sub-folders:")
    print("  - txt:                ", txt_dir)
    print("  - png:                ", png_dir)
    print("  - mesh:               ", mesh_dir)
    print("  - mesh_postprocessed: ", mesh_post_dir)

    master_ss = np.random.SeedSequence(
        int(time.time_ns()) if (random_seed is None) else int(random_seed)
    )
    children = master_ss.spawn(num_structures)

    seen_hashes = set()
    ref_masks = deque(maxlen=int(ref_cap))

    for k in range(1, num_structures + 1):
        seq = f"{k:03d}"
        child_ss = children[k - 1]
        seed_k = int(child_ss.generate_state(1, dtype=np.uint32)[0])

        attempt = 0
        while True:
            attempt += 1
            cfg = GeneratorConfig(
                N=N, phi_target=phi_target, phi_tol=phi_tol, K_max=K_max,
                random_seed=seed_k, shape_prob_alpha=shape_prob_alpha,
            )
            gen = StructuredGeometryGenerator(cfg)
            mask = gen.run()

            duplicate = False
            too_close = False
            if unique:
                h = mask_hash(mask)
                duplicate = (h in seen_hashes)
            if (min_hamming > 0.0) and (len(ref_masks) > 0):
                idxs = _balanced_indices(len(ref_masks), int(ref_sample))
                for idx in idxs:
                    if hamming_ratio(mask, ref_masks[idx]) < float(min_hamming):
                        too_close = True
                        break

            if duplicate or too_close:
                if attempt >= int(retries):
                    print("[{}] Warning: uniqueness/diversity not reached after {} retries; accepted."
                          .format(seq, retries))
                    break
                next_ss = np.random.SeedSequence(int(seed_k)).spawn(1)[0]
                seed_k = int(next_ss.generate_state(1, dtype=np.uint32)[0])
                continue

            if unique: seen_hashes.add(h)
            if min_hamming > 0.0: ref_masks.append(mask.copy())

            xg = np.linspace(0.0, 1.0, N)
            yg = np.linspace(0.0, 1.0, N)

            struct_txt = os.path.join(txt_dir, f"{seq}_data.txt")
            gen.export_comsol_txt(struct_txt)

            # NOTE: the title is drawn into the PNG read by the CNN; kept as in
            # the original dataset.
            png_file = os.path.join(png_dir, f"{seq}.png")
            save_grid_png(mask, xg, yg, png_file, title=f"Estructura {seq}", dpi=png_dpi)

            mesh_txt = os.path.join(mesh_dir, f"{seq}_mesh.txt")
            export_grid_to_comsol_mesh(mask, xg, yg, mesh_txt, model_name=f"estructura_{seq}")

            mask_post = postprocess_grid(mask, radius=post_radius, p_thr=post_pthr, n_iter=post_iters)
            mesh_post_txt = os.path.join(mesh_post_dir, f"{seq}_mesh_postprocessed.txt")
            export_grid_to_comsol_mesh(mask_post, xg, yg, mesh_post_txt, model_name=f"estructura_{seq}_post")

            if attempt > 1:
                print("[{}] Saved (attempts={}): {}, {}, {}, {}"
                      .format(seq, attempt,
                              os.path.basename(struct_txt),
                              os.path.basename(png_file),
                              os.path.basename(mesh_txt),
                              os.path.basename(mesh_post_txt)))
            else:
                print("[{}] Saved: {}, {}, {}, {}"
                      .format(seq,
                              os.path.basename(struct_txt),
                              os.path.basename(png_file),
                              os.path.basename(mesh_txt),
                              os.path.basename(mesh_post_txt)))
            break

        if sleep_between > 0:
            time.sleep(float(sleep_between))

    if save_pi_vectors:
        pi_vec_dir = os.path.join(session_dir, "pi_vectors")
        try:
            _save_pi_vectors_for_session(
                txt_dir=txt_dir, out_dir=pi_vec_dir,
                homology_dims=tuple(homology_dims),
                n_bins=tuple(n_bins), sigma=float(pi_sigma),
                min_persistence=float(pi_min_pers), round_decimals=int(pi_round_dec)
            )
        except ImportError as e:
            print("PI vectors not generated:", e)
    return session_dir
