import copy
import csv
import os

import torch
import torch.nn as nn


def find_file(name):
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (os.getcwd(), here):
        path = os.path.join(base, name)
        if os.path.exists(path):
            return path
    return name


def load(name):
    with open(find_file(name), newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    n_feat = len(header) - 1
    X = [[float(v) for v in r[:n_feat]] for r in rows]
    y = [int(float(r[n_feat])) for r in rows]
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)

    X_all, y_all = load("train.csv")
    X_test, y_test = load("test.csv")

    # No validation file: shuffle the training rows and split off a validation part.
    n = X_all.shape[0]
    perm = torch.randperm(n, generator=gen)
    n_val = int(round(0.2 * n))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]

    # Normalize with the training part only.
    mean = X_tr.mean(dim=0)
    std = X_tr.std(dim=0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    X_tr = (X_tr - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    n_tr = X_tr.shape[0]
    best_acc = -1.0
    best_epoch = -1
    best_state = None
    bad_epochs = 0

    for epoch in range(50):
        model.train()
        order = torch.randperm(n_tr, generator=gen)
        for start in range(0, n_tr, 32):
            idx = order[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()

        val_acc = accuracy(model, X_val, y_val)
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
    test_acc = accuracy(model, X_test, y_test)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
