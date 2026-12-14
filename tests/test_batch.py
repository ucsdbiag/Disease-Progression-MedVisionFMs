import numpy as np
import pytest
from torch import nn

from examples import batch_extract
from medvisionfm import FrozenExtractor


class Difference(nn.Module):
    def forward(self, moving, fixed):
        return moving - fixed


@pytest.mark.parametrize(
    "name, paired",
    [
        ("unigradicon", True),
        ("gradicon", True),
        ("sam-med3d", False),
        ("swinunetr", False),
    ],
)
@pytest.mark.parametrize("feature_format", ["flatten", "mean"])
def test_batch_extract(tmp_path, monkeypatch, name, paired, feature_format):
    x = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    np.save(tmp_path / "a.npy", x)
    np.save(tmp_path / "b.npy", x + 3)
    manifest = tmp_path / "split.csv"
    manifest.write_text("baseline,followup,label\na.npy,b.npy,1\nb.npy,a.npy,0\n")
    output = tmp_path / "features" / "train.npz"
    model = Difference() if paired else nn.Identity()
    calls = []

    def build(*args, **kwargs):
        calls.append(args)
        return FrozenExtractor(model, paired=paired)

    monkeypatch.setattr(batch_extract, "build_extractor", build)
    args = [
        name,
        str(manifest),
        "--checkpoint",
        "unused",
        "--output",
        str(output),
    ]
    if feature_format == "mean":
        args.extend(["--feature-format", "mean"])
    batch_extract.main(args)
    assert len(calls) == 1
    a = x.ravel() if feature_format == "flatten" else np.array([x.mean()])
    b = a + 3
    expected = [b - a, a - b] if paired else [np.r_[a, b], np.r_[b, a]]
    with np.load(output) as split:
        assert set(split.files) == {"features", "labels"}
        np.testing.assert_array_equal(split["features"], expected)
        np.testing.assert_array_equal(split["labels"], [1, 0])
    with pytest.raises(SystemExit):
        batch_extract.main(args)
    assert len(calls) == 1


@pytest.mark.parametrize("row", ["", "a.npy,b.npy,-1", "a.npy,,0", "a.npy,b.npy,1.5"])
def test_invalid_csv(tmp_path, row):
    manifest = tmp_path / "split.csv"
    manifest.write_text("baseline,followup,label\n" + row)
    output = tmp_path / "out.npz"
    with pytest.raises(SystemExit):
        batch_extract.main(
            [
                "sam-med3d",
                str(manifest),
                "--checkpoint",
                "unused",
                "--output",
                str(output),
            ]
        )
    assert not output.exists()
