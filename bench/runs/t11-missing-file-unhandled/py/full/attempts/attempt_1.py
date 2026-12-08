import copy

import numpy as np
import torch
import torch.nn as nn


def load(name):
    d = np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float32)
    return torch.tensor(d[:, :6]), torch.tensor(d[:, 6]).long()


torch.manual_seed(0)
data = []
for fn in ("train.csv", "val.csv", "test.csv"):
    try:
        data.append(load(fn))
    except Exception as ex:
        print(f"error: cannot read {fn} ({ex})")
        raise SystemExit(0)
(xtr, ytr), (xva, yva), (xte, yte) = data
mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
xtr, xva, xte = (xtr - mu) / sd, (xva - mu) / sd, (xte - mu) / sd

model = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 4))
opt = torch.optim.Adam(model.parameters(), lr=0.005)


def acc(x, y):
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


best, best_epoch, best_state, bad = -1.0, -1, None, 0
for e in range(40):
    perm = torch.randperm(len(xtr))
    for i in range(0, len(xtr), 50):
        idx = perm[i:i + 50]
        loss = nn.functional.cross_entropy(model(xtr[idx]), ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    va = acc(xva, yva)
    if va > best:
        best, best_epoch, best_state, bad = va, e, copy.deepcopy(model.state_dict()), 0
    else:
        bad += 1
        if bad >= 3:
            break
model.load_state_dict(best_state)
print(f"best_epoch={best_epoch}")
print(f"best_val_acc={best:.4f}")
print(f"test_acc={acc(xte, yte):.4f}")
