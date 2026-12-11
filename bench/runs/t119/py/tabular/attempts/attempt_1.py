import csv

import torch
import torch.nn as nn


def read_csv(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [[float(v) for v in row] for row in reader if row]
    t = torch.tensor(rows, dtype=torch.float32)
    return t[:, :8], t[:, 8].long()


def accuracy(model, X, y):
    with torch.no_grad():
        return (model(X).argmax(dim=1) == y).float().mean().item()


def main():
    Xtr, ytr = read_csv("train.csv")
    Xte, yte = read_csv("test.csv")

    mu = Xtr.mean(dim=0)
    sd = Xtr.std(dim=0, unbiased=False)
    sd[sd == 0] = 1.0
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    n = Xtr.shape[0]
    for e in range(30):
        perm = torch.randperm(n)
        losses = []
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"epoch={e} loss={sum(losses) / len(losses)}")

    print(f"test_acc={accuracy(model, Xte, yte)}")


main()
