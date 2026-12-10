import copy

import numpy as np
import torch
import torch.nn as nn


def load(name):
    try:
        data = np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    except Exception:
        return None
    if data.size == 0:
        return None
    return data


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(0)
    np.random.seed(0)

    raw = {}
    for name in ["train.csv", "val.csv", "test.csv"]:
        data = load(name)
        if data is None:
            print(f"error: cannot read {name}")
            return
        raw[name] = data

    tr = raw["train.csv"]
    va = raw["val.csv"]
    te = raw["test.csv"]

    X_tr = tr[:, :6]
    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std[std == 0] = 1.0

    def prep(d):
        X = (d[:, :6] - mean) / std
        y = d[:, 6].astype(np.int64)
        return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)

    Xt, yt = prep(tr)
    Xv, yv = prep(va)
    Xs, ys = prep(te)

    model = nn.Sequential(
        nn.Linear(6, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(),
        nn.Linear(32, 4),
    )
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.005)

    n = Xt.shape[0]
    batch = 50
    best_acc = -1.0
    best_epoch = -1
    best_state = None
    wait = 0
    for e in range(40):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()

        val_acc = accuracy(model, Xv, yv)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = e
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= 3:
                break

    model.load_state_dict(best_state)
    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_acc:.4f}")
    print(f"test_acc={accuracy(model, Xs, ys):.4f}")


if __name__ == "__main__":
    main()
