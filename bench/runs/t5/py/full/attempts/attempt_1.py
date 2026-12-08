import copy
import sys

import numpy as np
import torch
import torch.nn as nn


def load(name):
    try:
        data = np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
        if data.shape[1] != 7 or data.shape[0] == 0:
            raise ValueError("bad shape")
    except Exception as e:
        print(f"error: cannot read {name} ({type(e).__name__})")
        return None
    return data[:, :6], data[:, 6].astype(np.int64)


def main():
    sets = {}
    for name in ("train.csv", "val.csv", "test.csv"):
        r = load(name)
        if r is None:
            return 0
        sets[name] = r

    torch.manual_seed(0)
    np.random.seed(0)

    xtr, ytr = sets["train.csv"]
    mean = xtr.mean(axis=0)
    std = xtr.std(axis=0)
    std[std == 0] = 1.0

    def prep(x, y):
        return (torch.tensor((x - mean) / std, dtype=torch.float32),
                torch.tensor(y, dtype=torch.long))

    Xtr, Ytr = prep(*sets["train.csv"])
    Xva, Yva = prep(*sets["val.csv"])
    Xte, Yte = prep(*sets["test.csv"])

    model = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 4))
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    loss_fn = nn.CrossEntropyLoss()

    def acc(X, Y):
        model.eval()
        with torch.no_grad():
            return (model(X).argmax(1) == Y).float().mean().item()

    best_acc, best_epoch, best_state, bad = -1.0, -1, None, 0
    n = len(Xtr)
    for epoch in range(40):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 50):
            idx = perm[i:i + 50]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            opt.step()
        va = acc(Xva, Yva)
        if va > best_acc:
            best_acc, best_epoch, bad = va, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= 3:
                break

    model.load_state_dict(best_state)
    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_acc:.4f}")
    print(f"test_acc={acc(Xte, Yte):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
