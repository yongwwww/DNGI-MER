"""Run independent DNGI-MER module removals with the locked formal setup."""

from __future__ import annotations

import argparse

from formal_experiments import DATASETS, Run, run_all


SEEDS = (42, 66, 100)
VARIANTS = {
    "no_ore": ("--ablate-ore",),
    "no_mdc": ("--ablate-mdc",),
    "no_orf": ("--ablate-orf",),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    runs = [
        Run("dhf", dataset, seed, f"thesis_dhf_ablation_{name}_v1", extra)
        for dataset in args.datasets
        for name, extra in VARIANTS.items()
        for seed in SEEDS
    ]
    run_all(runs, args.device, args.epochs, patience=12, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
