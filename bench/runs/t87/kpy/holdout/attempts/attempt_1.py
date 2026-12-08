import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def main():
    d = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=9
    dt = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=9

    p = np.random.default_rng(0).permutation(len(d))
    tr, va = d[p[:640]], d[p[640:]]

    xtr = torch.tensor(tr[:, :8])
    ytr = torch.tensor(tr[:, 8]).long()
    xva = torch.tensor(va[:, :8])
    yva = torch.tensor(va[:, 8]).long()
    xte = torch.tensor(dt[:, :8])
    yte = torch.tensor(dt[:, 8]).long()

    mu = xtr.mean(dim=0)
    sd = xtr.std(dim=0)
    xtr = (xtr - mu) / sd
    xva = (xva - mu) / sd
    xte = (xte - mu) / sd

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    n = 640
    best = -1.0
    best_epoch = 0
    best_state = None
    bad = 0
    for epoch in range(50):
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc = (model(xva).argmax(1) == yva).float().mean().item()
        if acc > best:
            best = acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad = bad + 1
        if bad >= 5:
            break

    model.load_state_dict(best_state)
    with torch.no_grad():
        test_acc = (model(xte).argmax(1) == yte).float().mean().item()
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
