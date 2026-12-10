import copy
import csv

import torch
import torch.nn as nn


def load(name):
    try:
        with open(name, newline="") as f:
            reader = csv.reader(f)
            next(reader)
            rows = [[float(v) for v in row] for row in reader if row]
        return torch.tensor(rows, dtype=torch.float32)
    except (OSError, ValueError, StopIteration):
        return None


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    data = {}
    for name in ["train.csv", "val.csv", "test.csv"]:
        t = load(name)
        if t is None:
            print(f"error: cannot read {name}")
            return
        data[name] = t

    tr = data["train.csv"]
    mean = tr[:, :6].mean(dim=0)
    std = tr[:, :6].std(dim=0)
    Xtr = (tr[:, :6] - mean) / std
    ytr = tr[:, 6].long()
    va = data["val.csv"]
    Xva = (va[:, :6] - mean) / std
    yva = va[:, 6].long()
    te = data["test.csv"]
    Xte = (te[:, :6] - mean) / std
    yte = te[:, 6].long()

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(6, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(),
        nn.Linear(32, 4),
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    loss_fn = nn.CrossEntropyLoss()

    n = Xtr.shape[0]
    best_val = -1.0
    best_epoch = -1
    best_state = None
    stale = 0
    for epoch in range(40):
        perm = torch.randperm(n)
        for i in range(0, n, 50):
            idx = perm[i:i + 50]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        val_acc = accuracy(model, Xva, yva)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale == 3:
                break

    model.load_state_dict(best_state)
    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val}")
    print(f"test_acc={accuracy(model, Xte, yte)}")


if __name__ == "__main__":
    main()
