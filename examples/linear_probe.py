"""Train and evaluate a linear probe on saved feature matrices."""

import argparse
import json

import numpy as np

from medvisionfm.probe import evaluate, fit_probe


def load_split(path):
    with np.load(path, allow_pickle=False) as data:
        return data["features"], data["labels"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train", required=True, help="Training .npz with features and labels"
    )
    parser.add_argument(
        "--val",
        required=True,
        help="Validation .npz for choosing a checkpoint every 1,000 steps by accuracy",
    )
    parser.add_argument(
        "--test", required=True, help="Held-out .npz for final evaluation"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Classifier initialization seed (default: %(default)s)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for training and evaluation (default: %(default)s)",
    )
    args = parser.parse_args()

    probe = fit_probe(
        *load_split(args.train),
        *load_split(args.val),
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(evaluate(probe, *load_split(args.test)), indent=2))


if __name__ == "__main__":
    main()
