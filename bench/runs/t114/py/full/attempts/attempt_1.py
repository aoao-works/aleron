import copy
import csv

import torch
import torch.nn as nn


def read(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f)][1:]
    rows = [r for r in rows if r]
    x = torch.tensor([[float(v) for v in r[:6]] for r in rows], dtype=torch.float32)
    y = torch.tensor([int(float(r[6])) for r in rows], dtype=torch.long)
    return x, y


def accuracy(model, x, y):
    with torch.no_grad():
        return (model(x).argmax(dim=1) == y).float().mean().item()


def main():
    torch.manual_seed(0)
    data = {}
    for name in ["train.csv", "val.csv", "test.csv"]:
        try:
            data[name] = read(name)
        except (OSError, ValueError, IndexError):
            print(f"error: cannot read {name}")
            return

    xtr, ytr = data["train.csv"]
    xva, yva = data["val.csv"]
    xte, yte = data["test.csv"]

    mean = xtr.mean(dim=0)
    std = xtr.std(dim=0)
    xtr = (xtr - mean) / std
    xva = (xva - mean) / std
    xte = (xte - mean) / std

    model = nn.Sequential(
        nn.Linear(6, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(),
        nn.Linear(32, 4),
    )
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.005)

    n = xtr.shape[0]
    best_acc = -1.0
    best_epoch = -1
    best_state = None
    bad = 0
    for epoch in range(40):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, 50):
            idx = perm[start:start + 50]
            opt.zero_grad()
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

        model.eval()
        val_acc = accuracy(model, xva, yva)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= 3:
                break

    model.load_state_dict(best_state)
    model.eval()
    test_acc = accuracy(model, xte, yte)
    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_acc:.4f}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
