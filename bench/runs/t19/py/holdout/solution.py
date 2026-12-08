import copy

import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    return data[:, :8], data[:, 8].astype(np.int64)


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    X_all, y_all = load("train.csv")
    X_test, y_test = load("test.csv")

    # No validation file given: hold out 20% of train (stratified) for early stopping.
    val_idx = []
    for c in np.unique(y_all):
        idx = np.where(y_all == c)[0]
        rng.shuffle(idx)
        val_idx.extend(idx[: int(round(0.2 * len(idx)))].tolist())
    val_mask = np.zeros(len(y_all), dtype=bool)
    val_mask[val_idx] = True
    X_tr, y_tr = X_all[~val_mask], y_all[~val_mask]
    X_val, y_val = X_all[val_mask], y_all[val_mask]

    # Standardize using statistics from the training portion only.
    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std[std == 0] = 1.0

    def to_t(X):
        return torch.tensor((X - mean) / std, dtype=torch.float32)

    Xtr, Xval, Xte = to_t(X_tr), to_t(X_val), to_t(X_test)
    ytr = torch.tensor(y_tr)
    yval = torch.tensor(y_val)
    yte = torch.tensor(y_test)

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
    n = Xtr.shape[0]
    for epoch in range(50):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            b = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[b]), ytr[b])
            loss.backward()
            opt.step()
        val_acc = accuracy(Xval, yval)
        print(f"epoch={epoch} val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(Xte, yte)
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
