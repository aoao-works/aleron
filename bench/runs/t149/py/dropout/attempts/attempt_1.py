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
    xtr, ytr = load("train.csv")
    xva, yva = load("val.csv")
    xte, yte = load("test.csv")

    mean = xtr.mean(0)
    std = xtr.std(0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    xtr = (xtr - mean) / std
    xva = (xva - mean) / std
    xte = (xte - mean) / std

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(20, 64), nn.ReLU(), nn.Dropout(p=0.5), nn.Linear(64, 4)
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    def accuracy(x, y):
        model.eval()
        with torch.no_grad():
            return (model(x).argmax(1) == y).float().mean().item()

    n = xtr.shape[0]
    best_val = -1.0
    best_epoch = -1
    best_state = None
    for epoch in range(60):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 20):
            idx = perm[i:i + 20]
            opt.zero_grad()
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        val = accuracy(xva, yva)
        print(f"epoch={epoch} val_acc={val}")
        if val > best_val:
            best_val = val
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={accuracy(xte, yte)}")


if __name__ == "__main__":
    main()
