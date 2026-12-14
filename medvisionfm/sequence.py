"""Explicit temporal pairing without any dataset or file conventions."""

import torch

from .extractor import vectorize


def encode_sequence(
    extractor, volumes, *, strategy="single", atlas=None, feature_format="flatten"
):
    """Return [B,T,F] in supplied chronological order.

    For baseline and previous, self-pair the first visit. Pass only volumes
    available by the prediction cutoff. Each batch row must retain its order.
    """
    if strategy not in {"single", "atlas", "previous", "baseline"}:
        raise ValueError("Unknown pairing strategy")
    if (strategy == "single") == extractor.paired:
        raise ValueError("Pairing strategy is incompatible with this extractor")
    if (strategy == "atlas") != (atlas is not None):
        raise ValueError("Supply an atlas only for the atlas strategy")
    features = []
    for index, scan in enumerate(volumes):
        if index == 0:
            first = previous = scan
        fixed = {
            "single": None,
            "atlas": atlas,
            "baseline": first,
            "previous": previous,
        }[strategy]
        features.append(vectorize(extractor(scan, fixed), feature_format))
        previous = scan
    if not features:
        raise ValueError("Expected at least one volume")
    return torch.stack(features, dim=1)
