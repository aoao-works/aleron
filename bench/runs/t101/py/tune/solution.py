import csv

import torch
from torch import nn


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [r for r in reader if r]
    x = [[float(v) for v in r[:10]] for r in rows]
    y = [int(float(r[10])) for r in rows]
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(dim=1) == y).float().mean().item()


def train(x, y, lr, epochs, seed=0, on_epoch=None):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    n = x.shape[0]
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
        if on_epoch is not None:
            on_epoch(model, epoch)
    return model


def main():
    x_all, y_all = load("train.csv")
    x_test, y_test = load("test.csv")

    # Standardize with statistics from the training data only.
    mean = x_all.mean(dim=0)
    std = x_all.std(dim=0)
    std[std == 0] = 1.0
    x_all = (x_all - mean) / std
    x_test = (x_test - mean) / std

    # Hold out 20% of the training rows to choose the learning rate and epochs.
    gen = torch.Generator().manual_seed(1)
    perm = torch.randperm(x_all.shape[0], generator=gen)
    n_val = x_all.shape[0] // 5
    val_idx = perm[:n_val]
    fit_idx = perm[n_val:]
    x_fit, y_fit = x_all[fit_idx], y_all[fit_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]

    best_lr = None
    best_epochs = None
    best_acc = -1.0
    for lr in [0.03, 0.003]:
        history = []

        def record(model, epoch):
            history.append(accuracy(model, x_val, y_val))

        train(x_fit, y_fit, lr, 40, seed=0, on_epoch=record)
        for epoch, acc in enumerate(history, start=1):
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_epochs = epoch

    # Train on all training rows with the chosen settings and evaluate on test.
    model = train(x_all, y_all, best_lr, best_epochs, seed=0)
    test_acc = accuracy(model, x_test, y_test)

    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
