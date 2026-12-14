"""Extract features from a 3D scan or a moving and fixed scan pair."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .extractor import vectorize
from .models import MODELS, REGISTRATION_MODELS, build_extractor


def load_volume(path):
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if path.name.endswith((".nii", ".nii.gz")):
        import nibabel as nib

        image = nib.load(path)
        if image.ndim != 3:
            raise ValueError("Expected a single 3D NIfTI image")
        return image.get_fdata(dtype=np.float32)
    raise ValueError("Expected .npy, .nii, or .nii.gz")


def new_npz(value):
    path = Path(value)
    if path.suffix != ".npz" or path.exists():
        raise argparse.ArgumentTypeError("Expected a new .npz file")
    return path


def extraction_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("model", choices=MODELS, help="Frozen model to use")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Local weights for the selected model",
    )
    parser.add_argument(
        "--output",
        type=new_npz,
        required=True,
        help="Path to a new .npz file for the extracted features",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for extraction (default: %(default)s)",
    )
    parser.add_argument(
        "--normalization",
        choices=["none", "percentile", "zscore", "percentile-zscore"],
        help="Intensity normalization per scan. Defaults to percentile-zscore for "
        "sam-med3d and swinunetr, percentile otherwise.",
    )
    return parser


def main(argv=None):
    parser = extraction_parser(__doc__)
    parser.add_argument(
        "scan",
        type=Path,
        help="Input scan (.nii, .nii.gz, or .npy). For registration, "
        "this is the moving scan.",
    )
    parser.add_argument(
        "--fixed",
        type=Path,
        help="Fixed scan. Required for unigradicon and gradicon only.",
    )
    parser.add_argument(
        "--feature-format",
        choices=["spatial", "flatten", "mean"],
        default="spatial",
        help="Keep feature maps (spatial, default) or save one vector per example "
        "using all values (flatten) or channel averages (mean).",
    )
    args = parser.parse_args(argv)
    if args.model in REGISTRATION_MODELS:
        if args.fixed is None:
            parser.error(f"{args.model} requires --fixed")
    elif args.fixed is not None:
        parser.error(f"{args.model} takes a single scan. Omit --fixed.")
    scan = load_volume(args.scan)
    fixed = load_volume(args.fixed) if args.fixed else None
    extractor = build_extractor(
        args.model,
        args.checkpoint,
        device=args.device,
        normalization=args.normalization,
    )
    maps = extractor(scan, fixed)
    if args.feature_format != "spatial":
        maps = {"features": vectorize(maps, args.feature_format)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        np.savez(out, **{key: value.cpu().numpy() for key, value in maps.items()})
    for name, value in maps.items():
        print(name, tuple(value.shape))


if __name__ == "__main__":
    main()
