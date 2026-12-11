import copy
import csv

import torch
import torch.nn as nn


def load(name):
    with open(name, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [[float(v) for v in row] for row in reader if row]
    return torch.tensor(rows, dtype=torch.float32)


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    tr = load("train.csv")
    te = load("test.csv")
    mean = tr[:, :8].mean(dim=0)
    std = tr[:, :8].std(dim=0)
    Xtr = (tr[:, :8] - mean) / std
    ytr = tr[:, 8].long()
    Xte = (te[:, :8] - mean) / std
    yte = te[:, 8].long()

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    n = Xtr.shape[0]
    best_acc = -1.0
    best_epoch = -1
    best_state = None
    stale = 0
    for epoch in range(50):
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        # no validation file: the monitored accuracy is the training accuracy
        acc = accuracy(model, Xtr, ytr)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale == 5:
                break

    model.load_state_dict(best_state)
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={accuracy(model, Xte, yte)}")


if __name__ == "__main__":
    main()
