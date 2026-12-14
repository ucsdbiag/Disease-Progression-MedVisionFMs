import pytest
import torch

from medvisionfm.probe import evaluate, fit_probe


@pytest.mark.parametrize("classes", [2, 3])
def test_probe(classes):
    y = torch.arange(classes).repeat(8)
    x = torch.eye(classes)[y]
    args = (
        x[: 4 * classes],
        y[: 4 * classes],
        x[4 * classes : 6 * classes],
        y[4 * classes : 6 * classes],
    )
    model = fit_probe(*args, lr=0.1, steps=40, eval_every=5)
    metrics = evaluate(model, x[6 * classes :], y[6 * classes :])
    assert metrics["accuracy"] == metrics["roc_auc"] == 1
    assert evaluate(model, x[:1], y[:1])["roc_auc"] is None


def test_missing_class():
    x = torch.ones(2, 3)
    with pytest.raises(ValueError):
        fit_probe(x, [0, 2], x, [0, 1])
