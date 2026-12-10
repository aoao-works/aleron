import csv

import torch
import torch.nn as nn

FILES = ["train.csv", "val.csv", "test.csv"]


def load(name):
    with open(name, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    data = [[float(v) for v in r] for r in rows[1:]]
    x = torch.tensor([r[:-1] for r in data], dtype=torch.float32)
    y = torch.tensor([int(r[-1]) for r in data], dtype=torch.long)
    return x, y


def main():
    sets = {}
    for name in FILES:
        try:
            sets[name] = load(name)
        except (OSError, ValueError):
            print(f"error: cannot read {name}")
            return

    xtr, ytr = sets["train.csv"]
    xva, yva = sets["val.csv"]
    xte, yte = sets["test.csv"]

    mean = xtr.mean(0)
    std = xtr.std(0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    xtr = (xtr - mean) / std
    xva = (xva - mean) / std
    xte = (xte - mean) / std

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(6, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(),
        nn.Linear(32, 4),
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    loss_fn = nn.CrossEntropyLoss()

    def accuracy(x, y):
        with torch.no_grad():
            return (model(x).argmax(1) == y).float().mean().item()

    n = xtr.shape[0]
    best_val = -1.0
    best_epoch = -1
    best_state = None
    bad = 0
    for epoch in range(40):
        perm = torch.randperm(n)
        for i in range(0, n, 50):
            idx = perm[i:i + 50]
            opt.zero_grad()
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        val = accuracy(xva, yva)
        if val > best_val:
            best_val = val
            best_epoch = epoch
            bad = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break

    model.load_state_dict(best_state)
    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val}")
    print(f"test_acc={accuracy(xte, yte)}")


if __name__ == "__main__":
    main()
