"""Checkpoint adapters. Optional model libraries are imported on demand."""

import argparse
from pathlib import Path

import torch
from torch import nn

from .extractor import FrozenExtractor

REGISTRATION_MODELS = ("unigradicon", "gradicon")
MODELS = (*REGISTRATION_MODELS, "sam-med3d", "swinunetr")


def _state(path, name):
    # Some SAM training checkpoints include an argparse configuration.
    allowed = [argparse.Namespace] if name == "sam-med3d" else []
    with torch.serialization.safe_globals(allowed):
        data = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(data.get(key), dict):
            data = data[key]
            break
    return {k.removeprefix("module."): v for k, v in data.items()}


def _registration(state):
    from unigradicon import input_shape, make_network

    net = make_network(input_shape, include_last_step=True).regis_net
    net.load_state_dict({k.removeprefix("regis_net."): v for k, v in state.items()})
    stages = {
        "quarter": "netPhi.netPhi.net.netPhi.net.net",
        "half": "netPhi.netPhi.net.netPsi.net",
        "full1": "netPhi.netPsi.net",
        "full2": "netPsi.net",
    }
    return net, {key: path + ".downConvs.4" for key, path in stages.items()}


def _sam(state):
    import medim

    encoder = medim.create_model("SAM-Med3D", pretrained=False).image_encoder
    prefix = "image_encoder."
    weights = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    encoder.load_state_dict(weights or state)
    return encoder


class _SwinEncoder(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.swinViT = net.swinViT
        self.encoder4 = net.encoder4
        self.normalize = net.normalize

    def forward(self, x):
        return self.encoder4(self.swinViT(x, self.normalize)[2])


def _swin(state):
    from monai.networks.nets.swin_unetr import SwinUNETR, filter_swinunetr

    net = _SwinEncoder(
        SwinUNETR(img_size=(96,) * 3, in_channels=1, out_channels=2, feature_size=48)
    )
    weights = {}
    for key, value in state.items():
        item = (
            filter_swinunetr(key, value) if key.startswith("encoder.") else (key, value)
        )
        if item and item[0].startswith(("swinViT.", "encoder4.")):
            weights[item[0]] = item[1]
    net.load_state_dict(weights)
    return net


def build_extractor(name, checkpoint, *, device="cpu", normalization=None):
    """Load local weights strictly and return a frozen, callable extractor."""
    if name not in MODELS:
        raise ValueError(f"Choose one of {MODELS}")
    state = _state(Path(checkpoint), name)
    layers = None
    paired = name in REGISTRATION_MODELS
    if paired:
        model, layers = _registration(state)
        size, default = 175, "percentile"
    elif name == "sam-med3d":
        model = _sam(state)
        size, default = 128, "percentile-zscore"
    else:
        model = _swin(state)
        size, default = 96, "percentile-zscore"
    return FrozenExtractor(
        model,
        layers,
        paired=paired,
        device=device,
        size=size,
        normalization=default if normalization is None else normalization,
    )
