import copy
import csv
import random

import torch
from torch import nn


def load_csv(path):
    xs, ys = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            xs.append([float(v) for v in row[:-1]])
            ys.append(int(float(row[-1])))
    return xs, ys


def main():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)

    train_x, train_y = load_csv("train.csv")
    test_x, test_y = load_csv("test.csv")

    # No validation file: shuffle the training rows and split off a validation part.
    order = list(range(len(train_x)))
    random.Random(0).shuffle(order)
    n_val = len(order) // 5
    val_idx = order[:n_val]
    fit_idx = order[n_val:]

    fit_x = [train_x[i] for i in fit_idx]
    fit_y = [train_y[i] for i in fit_idx]
    val_x = [train_x[i] for i in val_idx]
    val_y = [train_y[i] for i in val_idx]

    fit_x = torch.tensor(fit_x, dtype=torch.float32)
    val_x = torch.tensor(val_x, dtype=torch.float32)
    test_x = torch.tensor(test_x, dtype=torch.float32)
    fit_y = torch.tensor(fit_y, dtype=torch.long)
    val_y = torch.tensor(val_y, dtype=torch.long)
    test_y = torch.tensor(test_y, dtype=torch.long)

    # Normalize with the fitting (training) part only.
    mean = fit_x.mean(dim=0)
    std = fit_x.std(dim=0, unbiased=False).clamp_min(1e-8)
    fit_x = (fit_x - mean) / std
    val_x = (val_x - mean) / std
    test_x = (test_x - mean) / std

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    def accuracy(x, y):
        model.eval()
        with torch.no_grad():
            pred = model(x).argmax(dim=1)
        return (pred == y).float().mean().item()

    n_fit = fit_x.shape[0]
    best_acc = -1.0
    best_epoch = -1
    best_state = None
    bad_epochs = 0

    for epoch in range(50):
        model.train()
        perm = torch.randperm(n_fit, generator=gen)
        for start in range(0, n_fit, 32):
            b = perm[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(fit_x[b]), fit_y[b])
            loss.backward()
            opt.step()

        val_acc = accuracy(val_x, val_y)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= 5:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(test_x, test_y)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
