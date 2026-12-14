"""Shared tensor preparation, temporary layer hooks and feature reduction."""

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _prepare(volume, device, size, normalization):
    x = torch.as_tensor(volume, dtype=torch.float32)
    if x.ndim == 3:
        x = x[None, None]
    if x.ndim != 5 or x.shape[1] != 1 or not x.numel():
        raise ValueError("Expected [D,H,W] or [B,1,D,H,W] with nonempty axes")
    if not x.isfinite().all():
        raise ValueError("Non-finite input volume")
    if normalization in ("percentile", "percentile-zscore"):
        # Compute independently per volume. NumPy also supports >2**24 voxels.
        import numpy as np

        hi = np.percentile(x.detach().cpu().numpy(), 99, axis=(2, 3, 4), keepdims=True)
        hi = torch.as_tensor(hi, device=x.device, dtype=x.dtype)
        lo = x.amin(dim=(2, 3, 4), keepdim=True)
        x = (x.minimum(hi) - lo) / (hi - lo).clamp_min(1e-8)
    x = x.to(device)
    if size is not None and x.shape[2:] != size:
        x = F.interpolate(x, size=size, mode="trilinear", align_corners=False)
    if normalization in ("zscore", "percentile-zscore"):
        dims = (2, 3, 4)
        x = (x - x.mean(dims, keepdim=True)) / x.std(
            dims, keepdim=True, unbiased=False
        ).clamp_min(1e-8)
    return x


def vectorize(features: Mapping, feature_format: str = "flatten") -> Tensor:
    """Concatenate maps in declaration order, preserving the batch axis."""
    if feature_format not in ("flatten", "mean") or not features:
        raise ValueError("Provide features and choose 'flatten' or 'mean'")
    parts = []
    for x in features.values():
        if x.ndim < 2:
            raise ValueError("Expected features with batch and channel axes")
        if feature_format == "mean" and x.ndim > 2:
            x = x.flatten(2).mean(2)
        parts.append(x.flatten(1))
    return torch.cat(parts, dim=1)


class FrozenExtractor:
    """Own a model in evaluation mode. Call with the moving volume first.

    layers maps output names to PyTorch submodule paths. Omit it for an
    encoder returning a single tensor. Each requested layer must run once.
    """

    def __init__(
        self,
        model: nn.Module,
        layers=None,
        *,
        paired=False,
        size=None,
        normalization="none",
        device="cpu",
    ):
        if normalization not in ("none", "percentile", "zscore", "percentile-zscore"):
            raise ValueError("Unknown normalization")
        if isinstance(size, int):
            size = (size,) * 3
        if size is not None and (len(size) != 3 or min(size) <= 0):
            raise ValueError("Provide three positive spatial dimensions")
        self.size = tuple(size) if size is not None else None
        self.normalization = normalization
        self.device = torch.device(device)
        self.paired = paired
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.layers = {
            name: model.get_submodule(path) for name, path in (layers or {}).items()
        }

    @torch.no_grad()
    def __call__(self, scan, fixed=None):
        """Return named feature tensors on the model device, including batch."""
        if self.paired != (fixed is not None):
            raise ValueError("Provide a fixed scan only for paired models.")
        volumes = (scan, fixed) if self.paired else (scan,)
        inputs = [
            _prepare(v, self.device, self.size, self.normalization) for v in volumes
        ]
        if self.paired and inputs[0].shape != inputs[1].shape:
            raise ValueError(
                "Moving and fixed scans must have matching shapes after resizing"
            )
        maps = {}

        def capture(name):
            def hook(module, args, output):
                if name in maps:
                    raise RuntimeError(f"Layer {name} ran more than once")
                if not isinstance(output, Tensor):
                    raise TypeError(f"Layer {name} must return a tensor")
                # A later in-place nonlinearity must not change a captured map.
                maps[name] = output.clone()

            return hook

        handles = []
        try:
            for name, layer in self.layers.items():
                handles.append(layer.register_forward_hook(capture(name)))
            output = self.model(*inputs)
        finally:
            for handle in handles:
                handle.remove()
        if not self.layers:
            if not isinstance(output, Tensor):
                raise TypeError("Select tensor layers for a multi-output network")
            return {"embedding": output}
        missing = self.layers.keys() - maps.keys()
        if missing:
            raise RuntimeError(f"Layers did not run: {sorted(missing)}")
        return {name: maps[name] for name in self.layers}
