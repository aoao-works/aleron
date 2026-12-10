import csv

import torch
import torch.nn as nn


def load(name):
    with open(name, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    data = [[float(v) for v in r] for r in rows[1:]]
    x = torch.tensor([r[:-1] for r in data], dtype=torch.float32)
    y = torch.tensor([int(r[-1]) for r in data], dtype=torch.long)
    return x, y


def main():
    xall, yall = load("train.csv")
    xte, yte = load("test.csv")

    # No validation file: hold out 20% of the training rows (fixed split) for monitoring.
    g = torch.Generator().manual_seed(0)
    perm0 = torch.randperm(xall.shape[0], generator=g)
    n_hold = xall.shape[0] // 5
    hold_idx = perm0[:n_hold]
    fit_idx = perm0[n_hold:]
    xtr, ytr = xall[fit_idx], yall[fit_idx]
    xva, yva = xall[hold_idx], yall[hold_idx]

    mean = xtr.mean(0)
    std = xtr.std(0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    xtr = (xtr - mean) / std
    xva = (xva - mean) / std
    xte = (xte - mean) / std

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    def accuracy(x, y):
        with torch.no_grad():
            return (model(x).argmax(1) == y).float().mean().item()

    n = xtr.shape[0]
    best_val = -1.0
    best_epoch = -1
    best_state = None
    bad = 0
    for epoch in range(50):
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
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
            if bad >= 5:
                break

    model.load_state_dict(best_state)
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={accuracy(xte, yte)}")


if __name__ == "__main__":
    main()
