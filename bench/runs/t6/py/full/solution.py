import copy
import csv
import sys

import numpy as np
import torch
from torch import nn


def load(filename):
    """Return (features, labels) as numpy arrays, or None if the file cannot be read."""
    try:
        with open(filename, newline="") as f:
            rows = [r for r in csv.reader(f) if r]
        data = rows[1:]  # skip header
        X = np.array([[float(v) for v in r[:-1]] for r in data], dtype=np.float32)
        y = np.array([int(float(r[-1])) for r in data], dtype=np.int64)
        if X.ndim != 2 or X.shape[0] == 0:
            return None
        return X, y
    except Exception:
        return None


def main():
    names = ["train.csv", "val.csv", "test.csv"]
    loaded = {}
    for name in names:
        res = load(name)
        if res is None:
            print(f"error: cannot read {name}")
            return
        loaded[name] = res

    Xtr, ytr = loaded["train.csv"]
    Xva, yva = loaded["val.csv"]
    Xte, yte = loaded["test.csv"]

    mean = Xtr.mean(axis=0)
    std = Xtr.std(axis=0)
    std[std == 0] = 1.0
    Xtr = (Xtr - mean) / std
    Xva = (Xva - mean) / std
    Xte = (Xte - mean) / std

    torch.manual_seed(0)
    np.random.seed(0)

    Xtr_t = torch.tensor(Xtr)
    ytr_t = torch.tensor(ytr)
    Xva_t = torch.tensor(Xva)
    yva_t = torch.tensor(yva)
    Xte_t = torch.tensor(Xte)
    yte_t = torch.tensor(yte)

    model = nn.Sequential(
        nn.Linear(6, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 4),
    )
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.005)

    def accuracy(X, y):
        model.eval()
        with torch.no_grad():
            pred = model(X).argmax(dim=1)
        model.train()
        return (pred == y).float().mean().item()

    batch_size = 50
    max_epochs = 40
    patience = 3

    best_val = -1.0
    best_epoch = -1
    best_test = None
    best_state = None
    bad_epochs = 0
    n = Xtr_t.shape[0]

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()

        val_acc = accuracy(Xva_t, yva_t)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    best_test = accuracy(Xte_t, yte_t)

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val:.4f}")
    print(f"test_acc={best_test:.4f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
