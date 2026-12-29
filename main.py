"""Train and evaluate RMMDRP. Default: five independent GDSC warm-start runs."""

import argparse
from pathlib import Path

from rmmdrp.config import SPLITS, get_cfg_defaults
from rmmdrp.training.runner import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("GDSC", "PRISM", "CCLE"), default="GDSC")
    parser.add_argument("--external_test", choices=["GDSC"], help="Training dataset for CCLE")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--split", choices=SPLITS, default="warmstart")
    modes.add_argument(
        "--experiment",
        choices=("single_omics", "missing_omics", "ablation", "factorial", "breast_holdout"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=get_cfg_defaults().train.seeds)
    parser.add_argument("--jobs", type=int, help="Number of seeds to run concurrently")
    parser.add_argument("--gdsc-run", type=Path, help="Pin the source GDSC run directory")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or (args.jobs is not None and args.jobs < 1):
        parser.error("Use distinct seeds and a positive job count.")
    if (args.dataset == "CCLE") != bool(args.external_test):
        parser.error("Use --dataset CCLE --external_test GDSC for external testing.")
    if args.dataset != "GDSC" and (args.experiment or args.split != "warmstart"):
        parser.error("Cold starts, ablations and case studies use GDSC.")
    task = args.experiment or (args.dataset if args.split == "warmstart" else args.split)
    run(task, args.seeds, args.jobs, args.gdsc_run)


if __name__ == "__main__":
    main()
