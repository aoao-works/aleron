import csv
import os

import torch
from torch import nn


def find_file(name):
    for d in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def load(path):
    xs, ys = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row or all(c.strip() == "" for c in row):
                continue
            xs.append([float(c) for c in row[:-1]])
            ys.append(int(float(row[-1])))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def make_model(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def train_one_epoch(model, opt, loss_fn, x, y, gen):
    model.train()
    n = x.shape[0]
    perm = torch.randperm(n, generator=gen)
    for i in range(0, n, 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(x[idx]), y[idx])
        loss.backward()
        opt.step()


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    train_x, train_y = load(find_file("train.csv"))
    test_x, test_y = load(find_file("test.csv"))

    # Standardize with statistics from the training data only.
    mean = train_x.mean(dim=0)
    std = train_x.std(dim=0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    train_x = (train_x - mean) / std
    test_x = (test_x - mean) / std

    # Choose lr and epochs on a validation split carved out of train.csv
    # (test.csv is only used for the final number).
    gen = torch.Generator().manual_seed(0)
    n = train_x.shape[0]
    perm = torch.randperm(n, generator=gen)
    n_val = n // 5
    val_idx = perm[:n_val]
    fit_idx = perm[n_val:]
    fit_x, fit_y = train_x[fit_idx], train_y[fit_idx]
    val_x, val_y = train_x[val_idx], train_y[val_idx]

    max_epochs = 40
    best_acc, best_lr, best_epochs = -1.0, None, None
    for lr in (0.03, 0.003):
        model = make_model(1)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        shuffle_gen = torch.Generator().manual_seed(2)
        for ep in range(1, max_epochs + 1):
            train_one_epoch(model, opt, loss_fn, fit_x, fit_y, shuffle_gen)
            acc = accuracy(model, val_x, val_y)
            if acc > best_acc:
                best_acc, best_lr, best_epochs = acc, lr, ep

    # Train on all of train.csv with the chosen settings and evaluate on test.csv.
    model = make_model(3)
    opt = torch.optim.Adam(model.parameters(), lr=best_lr)
    loss_fn = nn.CrossEntropyLoss()
    shuffle_gen = torch.Generator().manual_seed(4)
    for _ in range(best_epochs):
        train_one_epoch(model, opt, loss_fn, train_x, train_y, shuffle_gen)
    test_acc = accuracy(model, test_x, test_y)

    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
