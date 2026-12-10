"""Stage 1: generate the geometries of one family.

Reproduces the original generation command of each family (see
configs/generation.yaml). Every run creates a NEW session folder
``<generation_root>/<out>/V_solidos_<date>_<time>``; existing data are never
overwritten.

The dataset used in the article already exists, so this stage is NOT part of
the re-run; it documents how the data were made and lets anyone regenerate them.

Examples
--------
    python scripts\\01_generate.py --family islands            (full original run)
    python scripts\\01_generate.py --family ave_2              (an "ave" set)
    python scripts\\01_generate.py --family islands --num 5 --out test_gen
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from topobench import config                       # noqa: E402
from topobench.generation.batch import run_batch   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True,
                    help="explosive, islands, solids, max, optimal, ave_1, ave_2 or ave_3")
    ap.add_argument("--num", type=int, default=None, help="override the number of structures")
    ap.add_argument("--seed", type=int, default=None, help="override the master seed")
    ap.add_argument("--out", default=None,
                    help="output folder (default: <generation_root>/<family out>)")
    ap.add_argument("--no-pi-vectors", action="store_true",
                    help="skip the original GUDHI PI_VEC files (slow on large sessions)")
    args = ap.parse_args()

    paths = config.load_paths()
    gen = config.load_yaml("generation.yaml")
    if args.family not in gen["families"]:
        ap.error(f"unknown family {args.family!r}; choose from {list(gen['families'])}")
    generator, fam, base = config.generation_spec(paths, gen, args.family)
    d = gen["defaults"]

    # base layout for the generators that start from one ("max", "optimal", "ave_*")
    if base:
        os.environ["TOPO_BASE_FILE"] = base

    out = args.out or os.path.join(paths["generation_root"], fam["out"])
    session = run_batch(
        family=generator,
        num_structures=args.num if args.num is not None else fam["num"],
        N=d["N"], phi_target=d["phi"], phi_tol=d["phi_tol"], K_max=d["K_max"],
        shape_prob_alpha=tuple(d["alpha"]),
        random_seed=args.seed if args.seed is not None else fam["seed"],
        output_root=out, png_dpi=d["dpi"],
        post_radius=d["post_radius"], post_pthr=d["post_pthr"], post_iters=d["post_iter"],
        unique=d["unique"], retries=d["retries"], min_hamming=d["min_hamming"],
        ref_cap=d["ref_cap"], ref_sample=d["ref_sample"],
        save_pi_vectors=(d["save_pi_vectors"] and not args.no_pi_vectors),
        homology_dims=tuple(d["pi_dims"]), n_bins=tuple(d["pi_bins"]),
        pi_sigma=d["pi_sigma"], pi_min_pers=d["pi_min_pers"], pi_round_dec=d["pi_round_dec"],
    )
    print("\nDone:", session)


if __name__ == "__main__":
    main()
