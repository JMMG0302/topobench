"""Dataset assembly for the networks.

``build_dataset`` reads, for each data folder (configs/paths.yaml order), the
samples present in all of png/, txt/ and the dissipation (HD) folder, sorted by
sample number AS A STRING (as in all original notebooks; this order, with
seed 42, defines the train/validation split), and stores:

    data_derived/dataset.npz
        img_nearest  uint8 (N, 80, 80)  PNG -> grayscale -> 80x80 nearest-neighbour
                                         (implementations A and B)
        img_bicubic  uint8 (N, 80, 80)  PNG -> grayscale -> 80x80 Pillow default
                                         resampling, bicubic (implementation C)
        hd           float64 (N,)       dissipation of heat transport potential capacity
        regime, id   str (N,)           data folder and sample number

The network input is ``img / 255`` (float32), exactly as in the notebooks.
"""

import os
import re
from glob import glob

import numpy as np
from PIL import Image

from .. import config


def _lead_id(path):
    """Leading digits of the file name ('001_mesh_HD.txt' -> '001')."""
    m = re.match(r"\d+", os.path.basename(path))
    return m.group(0) if m else None


def _id_map(folder, pattern):
    out = {}
    for p in glob(os.path.join(folder, pattern)):
        i = _lead_id(p)
        if i:
            out[i] = p
    return out


def parse_hd(path):
    """Dissipation value of a COMSOL output file ('filename ...' / 'dispt value').

    Returns the last token of the file (implementation A); also checks that the
    first number found (implementations B and C) is the same value."""
    with open(path) as f:
        text = f.read()
    tokens = text.split()
    last = float(tokens[-1])
    first = None
    for t in text.replace(",", " ").split():
        try:
            first = float(t); break
        except ValueError:
            continue
    if first != last:
        raise ValueError(f"{path}: ambiguous dissipation value ({first} vs {last})")
    return last


def build_dataset(paths, progress=True):
    imgs_n, imgs_b, hd, regime, ids, skipped = [], [], [], [], [], {}
    for reg in paths["regimes"]:
        png = _id_map(config.subdir(paths, reg, "image_png"), "*.png")
        txt = _id_map(config.subdir(paths, reg, "geometry_txt"), "*_data.txt")
        hdm = _id_map(config.hd_dir(paths, reg), "*.txt")
        common = sorted(set(png) & set(txt) & set(hdm))           # string sort, as originally
        skipped[reg["name"]] = {"png_only": sorted(set(png) - set(common))[:20],
                                "n_png": len(png), "n_txt": len(txt), "n_hd": len(hdm),
                                "n_used": len(common)}
        for sid in common:
            im = Image.open(png[sid]).convert("L")
            imgs_n.append(np.asarray(im.resize((80, 80), Image.NEAREST), dtype=np.uint8))
            imgs_b.append(np.asarray(im.resize((80, 80)), dtype=np.uint8))
            hd.append(parse_hd(hdm[sid]))
            regime.append(reg["name"]); ids.append(sid)
        if progress:
            print(f"  {reg['name']:9s} {len(common)} samples")
    return dict(img_nearest=np.stack(imgs_n), img_bicubic=np.stack(imgs_b),
                hd=np.array(hd, dtype=np.float64), regime=np.array(regime),
                id=np.array(ids)), skipped


def dataset_path(paths):
    return os.path.join(config.output_dir(paths, "descriptors"), "dataset.npz")


def load_dataset(paths=None):
    paths = paths or config.load_paths()
    with np.load(dataset_path(paths)) as z:
        return {k: z[k] for k in z.files}


def make_split(n, test_size=0.2, seed=42):
    """80/20 random split of the pooled samples, as in the notebooks."""
    from sklearn.model_selection import train_test_split
    return train_test_split(np.arange(n), test_size=test_size, random_state=seed, shuffle=True)


def load_split(paths=None):
    paths = paths or config.load_paths()
    f = os.path.join(config.REPO_ROOT, "results", "split", "split_seed42.npz")
    with np.load(f) as z:
        return z["train_idx"], z["val_idx"]


def descriptor_rows(name, data, paths=None):
    """Descriptor array aligned with the rows of the dataset (by regime and id)."""
    from ..descriptors import store
    X, reg, ids = store.load(name, paths)
    index = {(r, i): k for k, (r, i) in enumerate(zip(reg, ids))}
    rows = [index[(r, i)] for r, i in zip(data["regime"], data["id"])]
    return X[np.array(rows)]
