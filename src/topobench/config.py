"""Read the YAML configuration files and resolve data paths.

All machine-specific paths live in ``configs/paths.local.yaml`` (your copy,
not tracked by git). ``configs/paths.yaml`` is the template with example paths;
it is read only when no local file exists. No other file in the repository
contains an absolute path, and log files record paths relative to the
repository or to the data folders (see ``rel``).
"""
import os
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load_yaml(name):
    """Load ``configs/<name>`` and return it as a dict."""
    with open(os.path.join(REPO_ROOT, "configs", name), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_paths():
    """Machine paths: configs/paths.local.yaml if present, else the template."""
    local = os.path.join(REPO_ROOT, "configs", "paths.local.yaml")
    return load_yaml("paths.local.yaml" if os.path.exists(local) else "paths.yaml")


def rel(path, paths=None):
    """Path as written into log files: relative to the repository
    (``data_derived/...``) or to a data root (``<documents>/...``,
    ``<ann>/...``), never the absolute machine path."""
    p = os.path.abspath(str(path))
    roots = [("", REPO_ROOT)]
    if paths:
        roots += [("<documents>", paths.get("documents")), ("<ann>", paths.get("ann"))]
    for tag, root in roots:
        if root and os.path.normcase(p).startswith(os.path.normcase(os.path.abspath(root)) + os.sep):
            r = os.path.relpath(p, root).replace(os.sep, "/")
            return f"{tag}/{r}" if tag else r
    return os.path.basename(p)


def load_training():
    return load_yaml("training.yaml")


def session_dir(paths, regime):
    """Absolute path of a regime's session folder."""
    return os.path.join(paths["documents"], regime["session"])


def hd_dir(paths, regime):
    """Absolute path of a regime's dissipation (HD) target folder."""
    hd = regime["hd"]
    base = paths["ann"] if hd["root"] == "ann" else session_dir(paths, regime)
    return os.path.join(base, hd["dir"])


def subdir(paths, regime, key):
    """Absolute path of a named sub-folder (see ``subdirs`` in paths.yaml)."""
    return os.path.join(session_dir(paths, regime), paths["subdirs"][key])


def output_dir(paths, key):
    """Absolute path of a repository output folder (created if missing)."""
    p = paths["outputs"][key]
    if not os.path.isabs(p):
        p = os.path.join(REPO_ROOT, p)
    os.makedirs(p, exist_ok=True)
    return p


def generation_spec(paths, gen, name):
    """Generator, settings and base file for one entry of generation.yaml.

    Returns ``(generator_family, entry, base_file_or_None)``. The base file is
    the topology-optimized layout for "max"/"optimal", or the dataset geometry
    listed under ``base`` for the "ave" sets.
    """
    entry = gen["families"][name]
    family = entry.get("generator", name)
    base = None
    if "base" in entry:
        regs = {r["name"]: r for r in paths["regimes"]}
        base = os.path.join(subdir(paths, regs[entry["base"]["regime"]], "geometry_txt"),
                            entry["base"]["file"])
    elif family in ("max", "optimal"):
        base = paths.get("topo_base_file") or None
    return family, entry, base
