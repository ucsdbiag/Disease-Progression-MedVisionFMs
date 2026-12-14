"""A full-batch linear classifier for frozen feature matrices."""

from copy import deepcopy

import torch
from torch import nn


def _split(x, y, device):
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    y = torch.as_tensor(y, device=device)
    if x.ndim != 2 or not x.numel() or y.shape != (len(x),):
        raise ValueError("Expected nonempty features [N,F] and targets [N]")
    if not x.isfinite().all() or not torch.equal(y, y.long()):
        raise ValueError("Use finite features and integer targets")
    return x, y.long()


def fit_probe(
    train_x,
    train_y,
    val_x,
    val_y,
    *,
    steps=10000,
    eval_every=1000,
    lr=1e-3,
    seed=42,
    device="cpu",
):
    """Fit a class-balanced AdamW probe, selecting by validation accuracy."""
    if min(steps, eval_every, lr) <= 0:
        raise ValueError("steps, eval_every and lr must be positive")
    x, y = _split(train_x, train_y, device)
    vx, vy = _split(val_x, val_y, device)
    classes = y.unique()
    count = len(classes)
    if count < 2 or not torch.equal(classes, torch.arange(count, device=device)):
        raise ValueError("Training classes must be contiguous from zero")
    if x.size(1) != vx.size(1) or vy.min() < 0 or vy.max() >= count:
        raise ValueError("Validation features or classes do not match training")
    weights = len(y) / (count * y.bincount().float())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = nn.Linear(x.size(1), count, device="cpu").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(weight=weights)
    best_score = -1
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        if step % eval_every == 0 or step == steps:
            with torch.no_grad():
                logits = model(vx)
                if not logits.isfinite().all():
                    raise FloatingPointError("Non-finite probe scores")
                score = (logits.argmax(1) == vy).float().mean().item()
                if score > best_score:
                    best_score = score
                    best = deepcopy(model.state_dict())
    model.load_state_dict(best)
    return model.eval()


@torch.no_grad()
def evaluate(model, test_x, test_y):
    """Return aggregate metrics using unrounded class probabilities."""
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        f1_score,
        roc_auc_score,
    )

    x, y = _split(test_x, test_y, model.weight.device)
    if x.size(1) != model.in_features or y.min() < 0 or y.max() >= model.out_features:
        raise ValueError("Test features or classes do not match training")
    probs = model(x).softmax(1).cpu().numpy()
    pred = probs.argmax(axis=1)
    target = y.cpu().numpy()
    complete = y.unique().numel() == model.out_features
    scores = {
        "accuracy": float(accuracy_score(target, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(target, pred))
        if complete
        else None,
        "macro_f1": float(f1_score(target, pred, average="macro", zero_division=0)),
        "roc_auc": None,
    }
    if complete:
        if model.out_features == 2:
            scores["roc_auc"] = float(roc_auc_score(target, probs[:, 1]))
            scores["average_precision"] = float(
                average_precision_score(target, probs[:, 1])
            )
        else:
            scores["roc_auc"] = float(roc_auc_score(target, probs, multi_class="ovr"))
    return scores
