import csv
import random

import torch
import torch.nn as nn


def load(path):
    xs, ys = [], []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            xs.append([float(v) for v in row[:8]])
            ys.append(int(row[8]))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def accuracy(model, x, y):
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(0)
    random.seed(0)

    x_train_all, y_train_all = load("train.csv")
    x_test, y_test = load("test.csv")

    # No validation file is given: hold out 20% of the training rows
    # (fixed seed) and monitor accuracy on that split. The test file is
    # never used for model selection.
    n = x_train_all.shape[0]
    gen = torch.Generator().manual_seed(0)
    perm = torch.randperm(n, generator=gen)
    n_val = n // 5
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    x_tr = x_train_all[tr_idx]
    y_tr = y_train_all[tr_idx]
    x_val = x_train_all[val_idx]
    y_val = y_train_all[val_idx]

    # Standardize using statistics of the training portion only.
    mean = x_tr.mean(dim=0)
    std = x_tr.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))
    x_tr = (x_tr - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    model = nn.Sequential(
        nn.Linear(8, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    batch_size = 32
    max_epochs = 50
    patience = 5

    best_acc = -1.0
    best_epoch = -1
    best_state = None
    bad_epochs = 0

    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(x_tr.shape[0])
        for start in range(0, x_tr.shape[0], batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        val_acc = accuracy(model, x_val, y_val)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    test_acc = accuracy(model, x_test, y_test)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
