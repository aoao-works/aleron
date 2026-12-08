import csv

import torch
from torch import nn


def read_rows(path):
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)
        rows = [[float(v) for v in row] for row in reader]
    return rows


def split_xy(rows):
    xs = [r[:10] for r in rows]
    ys = [int(r[10]) for r in rows]
    return torch.tensor(xs), torch.tensor(ys)


def train(x, y, lr, epochs):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = x.shape[0]
    for _ in range(epochs):
        order = torch.randperm(n)
        for start in range(0, n, 32):
            idx = order[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
    return model


def accuracy(model, x, y):
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    x_all, y_all = split_xy(read_rows("train.csv"))
    x_test, y_test = split_xy(read_rows("test.csv"))

    # The first 450 training rows fit the model; the last 150 choose the settings.
    x_fit = x_all[:450]
    y_fit = y_all[:450]
    x_val = x_all[450:]
    y_val = y_all[450:]

    mean = x_fit.mean(dim=0)
    std = x_fit.std(dim=0)
    x_fit = (x_fit - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    best_lr = 0.03
    best_epochs = 1
    best_acc = -1.0
    for lr in [0.03, 0.003]:
        for epochs in range(1, 41):
            model = train(x_fit, y_fit, lr, epochs)
            acc = accuracy(model, x_val, y_val)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_epochs = epochs

    model = train(x_fit, y_fit, best_lr, best_epochs)
    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={accuracy(model, x_test, y_test):.4f}")


main()
