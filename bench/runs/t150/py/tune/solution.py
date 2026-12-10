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


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def train_epoch(model, opt, loss_fn, X, y):
    n = X.shape[0]
    perm = torch.randperm(n)
    for i in range(0, n, 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(X[idx]), y[idx])
        loss.backward()
        opt.step()


def main():
    tr = load("train.csv")
    te = load("test.csv")
    mean = tr[:, :10].mean(dim=0)
    std = tr[:, :10].std(dim=0)
    Xtr = (tr[:, :10] - mean) / std
    ytr = tr[:, 10].long()
    Xte = (te[:, :10] - mean) / std
    yte = te[:, 10].long()

    # Choose lr and epochs on a validation split carved from the training set.
    fit_X, fit_y = Xtr[:450], ytr[:450]
    val_X, val_y = Xtr[450:], ytr[450:]
    loss_fn = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_lr = None
    best_epochs = None
    for lr in [0.03, 0.003]:
        torch.manual_seed(0)
        model = make_model()
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for epoch in range(40):
            train_epoch(model, opt, loss_fn, fit_X, fit_y)
            acc = accuracy(model, val_X, val_y)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_epochs = epoch + 1

    # Retrain on the full training set with the chosen settings.
    torch.manual_seed(0)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=best_lr)
    for epoch in range(best_epochs):
        train_epoch(model, opt, loss_fn, Xtr, ytr)

    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={accuracy(model, Xte, yte)}")


if __name__ == "__main__":
    main()
