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

    # Select lr and epochs on a validation split carved from train.csv; test is only for the final report.
    g = torch.Generator().manual_seed(0)
    perm0 = torch.randperm(xall.shape[0], generator=g)
    n_val = xall.shape[0] // 5
    val_idx = perm0[:n_val]
    fit_idx = perm0[n_val:]
    xfit, yfit = xall[fit_idx], yall[fit_idx]
    xva, yva = xall[val_idx], yall[val_idx]

    mean = xfit.mean(0)
    std = xfit.std(0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    xfit = (xfit - mean) / std
    xva = (xva - mean) / std
    xte = (xte - mean) / std

    def accuracy(model, x, y):
        with torch.no_grad():
            return (model(x).argmax(1) == y).float().mean().item()

    best_val = -1.0
    best_lr = None
    best_epochs = None
    best_state = None
    n = xfit.shape[0]
    for lr in [0.03, 0.003]:
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        for epoch in range(40):
            perm = torch.randperm(n)
            for i in range(0, n, 32):
                idx = perm[i:i + 32]
                opt.zero_grad()
                loss = loss_fn(model(xfit[idx]), yfit[idx])
                loss.backward()
                opt.step()
            val = accuracy(model, xva, yva)
            if val > best_val:
                best_val = val
                best_lr = lr
                best_epochs = epoch + 1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    final = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    final.load_state_dict(best_state)
    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={accuracy(final, xte, yte)}")


if __name__ == "__main__":
    main()
