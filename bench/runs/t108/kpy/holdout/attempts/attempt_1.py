import copy

import numpy as np
import torch
import torch.nn as nn


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
        return (pred == y).float().mean().item()


def main():
    train = np.loadtxt("train.csv", delimiter=",", skiprows=1)
    test = np.loadtxt("test.csv", delimiter=",", skiprows=1)

    x_tr_np = train[:, 0:8]
    x_te_np = test[:, 0:8]
    mean = x_tr_np.mean(axis=0)
    std = x_tr_np.std(axis=0)

    x_all = torch.tensor((x_tr_np - mean) / std, dtype=torch.float32)
    y_all = torch.tensor(train[:, 8], dtype=torch.int64)
    x_te = torch.tensor((x_te_np - mean) / std, dtype=torch.float32)
    y_te = torch.tensor(test[:, 8], dtype=torch.int64)

    # No validation file is given: hold out 20% of train.csv for early stopping.
    p = np.random.default_rng(0).permutation(x_all.shape[0])
    k = int(0.8 * x_all.shape[0])
    fit_idx = torch.tensor(p[:k], dtype=torch.int64)
    val_idx = torch.tensor(p[k:], dtype=torch.int64)
    x_tr = x_all[fit_idx]
    y_tr = y_all[fit_idx]
    x_va = x_all[val_idx]
    y_va = y_all[val_idx]

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    n = x_tr.shape[0]
    best_acc = -1.0
    best_epoch = 0
    best_model = copy.deepcopy(model)
    stale = 0

    for epoch in range(50):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()

        acc = accuracy(model, x_va, y_va)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_model = copy.deepcopy(model)
            stale = 0
        else:
            stale += 1
            if stale >= 5:
                break

    test_acc = accuracy(best_model, x_te, y_te)
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


main()
