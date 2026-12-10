"""Networks (Section 5.4, Table 2, Table S1).

Three implementations, kept as in the original notebooks:

* A (SV, ECC, PL)  - ``models_a.py``  (notebooks Network_SV / _ECC / _PL)
* B (PI_VEC, ECB)  - ``models_b.py``  (notebooks Network_PI_vec / _ECB)
* C (PI_IMG)       - ``models_c.py``  (notebook Network_PI_IMG)

Each provides six models: ``cnn`` (image only), ``tda`` (descriptor only),
``hybrid``, ``pcnn``, ``pinet`` and ``topocnn``.
"""

MODELS = ("cnn", "tda", "hybrid", "pcnn", "pinet", "topocnn")


def build_model(impl, name, tda_dim=None):
    """Instantiate model ``name`` of implementation ``impl`` ('A', 'B', 'C')."""
    if impl == "A":
        from .models_a import build
    elif impl == "B":
        from .models_b import build
    elif impl == "C":
        from .models_c import build
    else:
        raise ValueError(f"Unknown implementation {impl!r}")
    return build(name, tda_dim)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
