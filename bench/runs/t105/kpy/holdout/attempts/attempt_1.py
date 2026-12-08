import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def main():
    try:
        d = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=9
    except OSError:
        print("error: cannot read train.csv")
        return
    try:
        dt = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=9
    except OSError:
        print("error: cannot read test.csv")
        return

    p = np.random.default_rng(0).permutation(len(d))
    tr, va = d[p[:640]], d[p[640:]]

    xtr = torch.tensor(tr[:, :8])
    ytr = torch.tensor(tr[:, 8]).long()
    xva = torch.tensor(va[:, :8])
    yva = torch.tensor(va[:, 8]).long()
    xte = torch.tensor(dt[:, :8])
    yte = torch.tensor(dt[:, 8]).long()

    mean = xtr.mean(dim=0)
    std = xtr.std(dim=0)
    xtr = (xtr - mean) / std
    xva = (xva - mean) / std
    xte = (xte - mean) / std

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loader = DataLoader(TensorDataset(xtr, ytr), batch_size=32, shuffle=True)

    best = -1.0
    best_epoch = 0
    bad = 0
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(50):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(xva)
            va_acc = (logits.argmax(1) == yva).float().mean().item()
        if va_acc > best:
            best = va_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break

    print(f"best_epoch={best_epoch}")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(xte)
        test_acc = (logits.argmax(1) == yte).float().mean().item()
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
