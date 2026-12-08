import csv

import numpy as np
import torch
from torch import nn


def load(path):
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)
        rows = [r for r in reader if r]
    x = np.array([[float(v) for v in r[:10]] for r in rows], dtype=np.float32)
    y = np.array([int(float(r[10])) for r in rows], dtype=np.int64)
    return x, y


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    model.train()
    return (pred == y).float().mean().item()


def train_epochs(x, y, lr, epochs, eval_sets=None, seed=0):
    """Train for `epochs` epochs; return the model and per-epoch accuracies on eval_sets."""
    torch.manual_seed(seed)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    n = x.shape[0]
    history = []
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, 32):
            idx = perm[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
        if eval_sets is not None:
            history.append(accuracy(model, *eval_sets))
    return model, history


def main():
    xtr, ytr = load("train.csv")
    xte, yte = load("test.csv")

    # Standardize with statistics from the training data only.
    mean = xtr.mean(axis=0)
    std = xtr.std(axis=0)
    std[std == 0] = 1.0
    xtr = (xtr - mean) / std
    xte = (xte - mean) / std

    xtr_t = torch.tensor(xtr)
    ytr_t = torch.tensor(ytr)
    xte_t = torch.tensor(xte)
    yte_t = torch.tensor(yte)

    # Select lr and epochs by 5-fold cross-validation on the training data
    # (the test set is not used for selection). Accuracy per epoch is averaged
    # over the folds to reduce noise from any single split.
    rng = np.random.RandomState(0)
    order = torch.tensor(rng.permutation(xtr.shape[0]))
    folds = [order[i::5] for i in range(5)]
    max_epochs = 40

    best_acc = -1.0
    best_lr = None
    best_epochs = None
    for lr in [0.03, 0.003]:
        fold_hist = np.zeros(max_epochs)
        for k in range(5):
            val_idx = folds[k]
            fit_idx = torch.cat([folds[j] for j in range(5) if j != k])
            _, history = train_epochs(
                xtr_t[fit_idx], ytr_t[fit_idx], lr, max_epochs,
                eval_sets=(xtr_t[val_idx], ytr_t[val_idx]), seed=k,
            )
            fold_hist += np.array(history)
        fold_hist /= 5
        for ep, acc in enumerate(fold_hist, start=1):
            # Strictly greater keeps the earliest epoch count on ties.
            if acc > best_acc:
                best_acc = float(acc)
                best_lr = lr
                best_epochs = ep

    # Retrain on all training data with the chosen settings and evaluate on test.
    model, _ = train_epochs(xtr_t, ytr_t, best_lr, best_epochs)
    test_acc = accuracy(model, xte_t, yte_t)

    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
