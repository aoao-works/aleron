import copy
import csv

import torch
from torch import nn


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [row for row in reader if row]
    x = [[float(v) for v in row[:8]] for row in rows]
    y = [int(float(row[8])) for row in rows]
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)

    x_all, y_all = load("train.csv")
    x_test, y_test = load("test.csv")

    # Shuffle the training rows and split off a validation part (20%).
    n = x_all.shape[0]
    perm = torch.randperm(n, generator=gen)
    n_val = n // 5
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    x_tr = x_all[tr_idx]
    y_tr = y_all[tr_idx]
    x_val = x_all[val_idx]
    y_val = y_all[val_idx]

    # Normalize with the training part only.
    mean = x_tr.mean(dim=0)
    std = x_tr.std(dim=0)
    std = torch.where(std == 0, torch.ones_like(std), std)
    x_tr = (x_tr - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    best_acc = -1.0
    best_epoch = -1
    best_state = None
    bad_epochs = 0
    m = x_tr.shape[0]

    for epoch in range(50):
        model.train()
        order = torch.randperm(m, generator=gen)
        for start in range(0, m, 32):
            b = order[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(x_tr[b]), y_tr[b])
            loss.backward()
            opt.step()

        val_acc = accuracy(model, x_val, y_val)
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
    test_acc = accuracy(model, x_test, y_test)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
