import csv
import os

import torch
from torch import nn

LRS = [0.03, 0.003]
MAX_EPOCHS = 40
BATCH = 32
VAL_FRAC = 0.2


def find(name):
    """Look for a data file in the working directory, then next to this script."""
    for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def load(name):
    xs, ys = [], []
    with open(find(name), newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            xs.append([float(v) for v in row[:10]])
            ys.append(int(float(row[10])))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def make_model(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    model.train()
    return (pred == y).float().mean().item()


def train_run(x, y, lr, epochs, seed, x_eval=None, y_eval=None):
    """Train for `epochs` epochs. If x_eval is given, return the eval accuracy after each epoch."""
    model = make_model(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    n = x.shape[0]
    history = []
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, BATCH):
            idx = perm[start:start + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
        if x_eval is not None:
            history.append(accuracy(model, x_eval, y_eval))
    return model, history


def main():
    x_train, y_train = load("train.csv")
    x_test, y_test = load("test.csv")

    # Standardize with statistics from the training data only.
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    # Select lr and epochs on a held-out part of the training data (not on test.csv).
    gen = torch.Generator().manual_seed(12345)
    perm = torch.randperm(x_train.shape[0], generator=gen)
    n_val = int(round(VAL_FRAC * x_train.shape[0]))
    val_idx, fit_idx = perm[:n_val], perm[n_val:]
    x_fit, y_fit = x_train[fit_idx], y_train[fit_idx]
    x_val, y_val = x_train[val_idx], y_train[val_idx]

    best_acc, best_lr, best_epochs = -1.0, None, None
    for lr in LRS:
        _, history = train_run(x_fit, y_fit, lr, MAX_EPOCHS, seed=0, x_eval=x_val, y_eval=y_val)
        for e, acc in enumerate(history, start=1):
            # Strict '>' keeps the earliest epoch on ties.
            if acc > best_acc:
                best_acc, best_lr, best_epochs = acc, lr, e

    # Retrain on the full training set with the chosen settings and evaluate on test.
    model, _ = train_run(x_train, y_train, best_lr, best_epochs, seed=0)
    test_acc = accuracy(model, x_test, y_test)

    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
