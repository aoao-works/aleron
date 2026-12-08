import copy

import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    return data[:, :-1].astype(np.float32), data[:, -1].astype(np.int64)


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    X_all, y_all = load("train.csv")
    X_test, y_test = load("test.csv")

    # No validation file: hold out a stratified 20% of train (the file may be sorted by label).
    tr_idx, va_idx = [], []
    for c in np.unique(y_all):
        idx = np.where(y_all == c)[0]
        rng.shuffle(idx)
        n_va = int(round(0.2 * len(idx)))
        va_idx.extend(idx[:n_va].tolist())
        tr_idx.extend(idx[n_va:].tolist())
    tr_idx = np.array(tr_idx)
    va_idx = np.array(va_idx)
    rng.shuffle(tr_idx)

    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_va, y_va = X_all[va_idx], y_all[va_idx]

    # Standardize using statistics of the training portion only.
    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std[std == 0] = 1.0
    X_tr = (X_tr - mean) / std
    X_va = (X_va - mean) / std
    X_te = (X_test - mean) / std

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)
    y_va_t = torch.tensor(y_va, dtype=torch.long)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)
    y_te_t = torch.tensor(y_test, dtype=torch.long)

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    def accuracy(X, y):
        model.eval()
        with torch.no_grad():
            pred = model(X).argmax(dim=1)
        model.train()
        return (pred == y).float().mean().item()

    best_acc = -1.0
    best_epoch = -1
    best_state = None
    bad = 0
    n = X_tr_t.shape[0]
    for epoch in range(50):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            b = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(X_tr_t[b]), y_tr_t[b])
            loss.backward()
            opt.step()
        va_acc = accuracy(X_va_t, y_va_t)
        print(f"epoch={epoch} val_acc={va_acc:.4f}")
        if va_acc > best_acc:
            best_acc = va_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(X_te_t, y_te_t)
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
