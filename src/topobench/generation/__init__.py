"""Geometry generation (Section 5.1 of the article).

Five families of 80 x 80 binary layouts with conductive volume fraction 0.4:

* ``explosive`` - thresholded random field (radial centres + multi-scale noise)
* ``islands``   - separated geometric inclusions (circles, squares, triangles)
* ``solids``    - overlapping geometric inclusions
* ``max``       - topology-optimized base geometry, random rotation (+-45 deg)
                  and translation (+-8 px)
* ``optimal``   - same base plus a simulated-annealing perturbation
                  (pixel flips and block swaps)

``batch.py`` runs any of them and writes txt / png / COMSOL mesh files.
"""

FAMILIES = ("explosive", "islands", "solids", "max", "optimal")


def get_generator(family):
    """Return ``(GeneratorConfig, StructuredGeometryGenerator)`` for a family."""
    if family == "explosive":
        from . import explosive as m
    elif family == "islands":
        from . import islands as m
    elif family == "solids":
        from . import solids as m
    elif family == "max":
        from . import max as m
    elif family == "optimal":
        from . import optimal as m
    else:
        raise ValueError(f"Unknown family {family!r}; choose from {FAMILIES}")
    return m.GeneratorConfig, m.StructuredGeometryGenerator
