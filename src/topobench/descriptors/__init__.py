"""Topological descriptors (Sections 4 and 5.3 of the article).

Corrected implementations, following Section 5.3:

* Filtration: sublevel sets of the Manhattan (taxicab) distance to the
  conductive material, {d(x) <= t}, t = 0, 1, 2, ...
* Complex: vertex-based cubical complex (pixels are vertices). Conductive
  pixels are 4-connected and the non-conductive phase (holes) 8-connected.
* Boundary: transparent; a non-conductive region touching the image border is
  not a hole.
* Euler characteristic from cell counts, chi = V - E_h - E_v + F (Eq. 25).

Descriptors (``DESCRIPTORS``):

==========  ====================================================  ==========
name        content                                               size
==========  ====================================================  ==========
SV          20 largest H0 + 20 largest H1 lifetimes               40
PL          persistence landscapes, K = 5 layers, T = 40, x2      400
ECC         Euler characteristic curve chi(t), t = 0..79          80
ECB         Euler characteristic bands of the conductive phase    4 x 80 / k
PI_IMG      2-channel persistence image (H0, H1), 32 x 32         2 x 32 x 32
PI_VEC      PI_IMG flattened                                      2048
==========  ====================================================  ==========

The original code that produced the descriptors of the first submission is in
``topobench.descriptors.original``.
"""

DESCRIPTORS = ("SV", "PL", "ECC", "ECB", "PI_IMG", "PI_VEC")


def get(name):
    """Return the module implementing a corrected descriptor."""
    from importlib import import_module
    mod = {"SV": "sv", "PL": "pl", "ECC": "ecc", "ECB": "ecb",
           "PI_IMG": "pi_img", "PI_VEC": "pi_vec"}[name]
    return import_module(f"{__name__}.{mod}")
