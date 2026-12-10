"""ORIGINAL descriptor code of the first submission, kept to reproduce the
released descriptor files exactly. Not used for the re-run.

Original PI_VEC: computed during geometry generation by
``topobench.generation.batch._save_pi_vectors_for_session`` (GUDHI cubical
complex on the 0/1 pixel values, ranges global over the generation session).
"""

FILES = {
    # descriptor: (module, sub-folder of each session, file pattern)
    "SV":     ("sv",     "simple",        "{id}_data.txt"),
    "PL":     ("pl",     "PL",            "{id}_data.txt"),
    "ECC":    ("ecc",    "ECC",           "{id}_data.txt"),
    "ECB":    ("ecb",    "euler_mod\\k_2", "{id}_data_euler_k2.txt"),
    "PI_IMG": ("pi_img", "PI_npy",        "{id}_data.npy"),
}


def get(name):
    from importlib import import_module
    return import_module(f"{__name__}.{FILES[name][0]}")
