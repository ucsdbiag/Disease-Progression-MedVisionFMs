import numpy as np
import pytest
import torch
from torch import nn

from medvisionfm import FrozenExtractor, cli, encode_sequence, vectorize


class Difference(nn.Module):
    def forward(self, moving, fixed):
        return moving - fixed


def test_hooks_preserve_order_and_activations():
    model = nn.Sequential(nn.Identity(), nn.ReLU(inplace=True), nn.Conv3d(1, 2, 1))
    extractor = FrozenExtractor(model, {"last": "2", "first": "0"})
    maps = extractor(-torch.ones(2, 1, 4, 4, 4))
    assert list(maps) == ["last", "first"]
    assert maps["first"].max() == -1
    assert not model.training and not model[2].weight.requires_grad
    assert not model[0]._forward_hooks
    assert vectorize(maps).shape == (2, 192)
    assert vectorize(maps, "mean").shape == (2, 3)


def test_hooks_cleaned_on_failure():
    model = nn.Sequential(nn.Identity(), nn.Conv3d(2, 2, 1))
    with pytest.raises(RuntimeError):
        FrozenExtractor(model, {"first": "0"})(torch.ones(3, 3, 3))
    assert not model[0]._forward_hooks


@pytest.mark.parametrize(
    "strategy, expected",
    [("baseline", [0, 1, 3]), ("previous", [0, 1, 2]), ("atlas", [1, 2, 4])],
)
def test_pair_direction(strategy, expected):
    volumes = [torch.full((2, 2, 2), v) for v in [2, 3, 5]]
    out = encode_sequence(
        FrozenExtractor(Difference(), paired=True),
        volumes,
        strategy=strategy,
        feature_format="mean",
        atlas=torch.ones(2, 2, 2) if strategy == "atlas" else None,
    )
    assert out.shape == (1, 3, 1)
    assert out.flatten().tolist() == expected


def test_normalization_per_volume():
    x = torch.stack([torch.ones(1, 4, 4, 4), torch.randn(1, 4, 4, 4)])
    encoder = FrozenExtractor(nn.Identity(), size=8, normalization="percentile-zscore")
    out = encoder(x)["embedding"]
    assert out.shape == (2, 1, 8, 8, 8)
    assert out[0].count_nonzero() == 0
    torch.testing.assert_close(out[1], encoder(x[1, 0])["embedding"][0])


def test_invalid_inputs():
    encoder = FrozenExtractor(nn.Identity())
    volume = torch.zeros(4, 4, 4)
    with pytest.raises(ValueError):
        encoder(volume, volume)
    with pytest.raises(ValueError):
        encoder(volume[None])
    with pytest.raises(ValueError):
        encoder(volume * float("nan"))
    with pytest.raises(ValueError):
        encode_sequence(encoder, [])
    with pytest.raises(ValueError):
        FrozenExtractor(Difference(), paired=True)(volume)


def test_cli(tmp_path, monkeypatch):
    import nibabel as nib

    x = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    nib.save(nib.Nifti1Image(x, np.eye(4)), tmp_path / "v.nii.gz")
    np.save(tmp_path / "r.npy", x - 1)
    monkeypatch.setattr(
        cli,
        "build_extractor",
        lambda *a, **kw: FrozenExtractor(Difference(), paired=True),
    )
    output = tmp_path / "out.npz"
    args = [
        "gradicon",
        str(tmp_path / "v.nii.gz"),
        "--fixed",
        str(tmp_path / "r.npy"),
        "--checkpoint",
        "unused",
        "--feature-format",
        "mean",
        "--output",
        str(output),
    ]
    cli.main(args)
    with np.load(output) as data:
        assert data.files == ["features"]
        assert data["features"].tolist() == [[1.0]]
    with pytest.raises(SystemExit):
        cli.main(args)
