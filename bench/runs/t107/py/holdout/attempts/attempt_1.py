import copy
import csv

import torch
from torch import nn


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [[float(v) for v in row] for row in reader if row]
    data = torch.tensor(rows, dtype=torch.float32)
    return data[:, :8], data[:, 8].long()


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(0)
    g = torch.Generator()
    g.manual_seed(0)

    Xtr, ytr = load("train.csv")
    Xte, yte = load("test.csv")

    mu = Xtr.mean(dim=0)
    sd = Xtr.std(dim=0)
    sd[sd == 0] = 1.0
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    n = Xtr.shape[0]
    best_acc = -1.0
    best_epoch = -1
    best_state = None
    wait = 0

    for epoch in range(50):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

        # No validation file: the monitored accuracy is the training accuracy.
        acc = accuracy(model, Xtr, ytr)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= 5:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, Xte, yte)
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
