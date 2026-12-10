import csv

import torch
from torch import nn


def read_split(name):
    """Return (X, y) as lists, or None if the file cannot be read or parsed."""
    try:
        with open(name, newline="", encoding="utf-8-sig") as f:
            rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
        rows = rows[1:]  # skip header line
        if not rows:
            return None
        X = [[float(v) for v in r[:-1]] for r in rows]
        y = [int(float(r[-1])) for r in rows]
        width = len(X[0])
        if width == 0 or any(len(x) != width for x in X):
            return None
        return X, y
    except (OSError, ValueError, IndexError):
        return None


def main():
    splits = {}
    for name in ("train.csv", "val.csv", "test.csv"):
        s = read_split(name)
        if s is None:
            print(f"error: cannot read {name}")
            return
        splits[name] = s

    Xtr = torch.tensor(splits["train.csv"][0], dtype=torch.float32)
    ytr = torch.tensor(splits["train.csv"][1], dtype=torch.long)
    Xva = torch.tensor(splits["val.csv"][0], dtype=torch.float32)
    yva = torch.tensor(splits["val.csv"][1], dtype=torch.long)
    Xte = torch.tensor(splits["test.csv"][0], dtype=torch.float32)
    yte = torch.tensor(splits["test.csv"][1], dtype=torch.long)

    # Standardize with training-set statistics.
    mean = Xtr.mean(dim=0)
    std = Xtr.std(dim=0)
    std = torch.where(std == 0, torch.ones_like(std), std)
    Xtr = (Xtr - mean) / std
    Xva = (Xva - mean) / std
    Xte = (Xte - mean) / std

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(6, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 4),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    loss_fn = nn.CrossEntropyLoss()

    def accuracy(X, y):
        model.eval()
        with torch.no_grad():
            pred = model(X).argmax(dim=1)
            return (pred == y).float().mean().item()

    n = Xtr.shape[0]
    best_val = -1.0
    best_epoch = -1
    best_test = 0.0
    stale = 0

    for epoch in range(40):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 50):
            idx = perm[i:i + 50]
            optimizer.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()

        val_acc = accuracy(Xva, yva)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_test = accuracy(Xte, yte)
            stale = 0
        else:
            stale += 1
            if stale >= 3:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val:.4f}")
    print(f"test_acc={best_test:.4f}")


if __name__ == "__main__":
    main()
