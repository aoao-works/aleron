import csv

import torch
import torch.nn as nn


def read_csv(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [[float(v) for v in row] for row in reader if row]
    t = torch.tensor(rows, dtype=torch.float32)
    X = t[:, :64].reshape(-1, 1, 8, 8)
    y = t[:, 64].long()
    return X, y


def accuracy(model, X, y):
    with torch.no_grad():
        return (model(X).argmax(dim=1) == y).float().mean().item()


def main():
    Xtr, ytr = read_csv("train.csv")
    Xte, yte = read_csv("test.csv")

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 2 * 2, 4),
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    n = Xtr.shape[0]
    for _ in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

    print(f"test_acc={accuracy(model, Xte, yte)}")


main()
