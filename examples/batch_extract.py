"""Extract one labeled feature vector per baseline and follow-up pair."""

import csv
from pathlib import Path

import numpy as np

from medvisionfm import build_extractor, encode_sequence, vectorize
from medvisionfm.cli import extraction_parser, load_volume


def main(argv=None):
    parser = extraction_parser(__doc__)
    parser.add_argument(
        "pairs_csv", type=Path, help="CSV with baseline,followup,label columns"
    )
    parser.add_argument(
        "--feature-format",
        choices=["flatten", "mean"],
        default="flatten",
        help="Use all values (default) or the spatial mean of each channel",
    )
    args = parser.parse_args(argv)
    with args.pairs_csv.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("Expected a header and at least one scan pair")
    labels = np.empty(len(rows), dtype=np.int64)
    for i, row in enumerate(rows):
        try:
            labels[i] = int(row["label"])
            if labels[i] < 0 or not row["baseline"] or not row["followup"]:
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            parser.error(
                f"Row {i + 2} needs baseline, followup and a nonnegative integer label"
            )

    extractor = build_extractor(
        args.model,
        args.checkpoint,
        device=args.device,
        normalization=args.normalization,
    )
    for i, row in enumerate(rows):
        baseline = load_volume(args.pairs_csv.parent / row["baseline"])
        followup = load_volume(args.pairs_csv.parent / row["followup"])
        if baseline.ndim != 3 or followup.ndim != 3:
            parser.error(f"Row {i + 2} needs one 3D image per visit")
        if extractor.paired:
            vector = vectorize(extractor(followup, baseline), args.feature_format)
        else:
            vector = encode_sequence(
                extractor, [baseline, followup], feature_format=args.feature_format
            ).flatten(1)
        if i == 0:
            features = np.empty((len(rows), vector.shape[1]), dtype=np.float32)
        features[i] = vector[0].cpu().numpy()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        np.savez(out, features=features, labels=labels)
    print("features", features.shape, "labels", labels.shape)


if __name__ == "__main__":
    main()
