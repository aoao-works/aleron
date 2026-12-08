import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def main():
    try:
        d = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=9
    except OSError:
        print("error: cannot read train.csv")
        sys.exit(1)
    try:
        t = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=9
    except OSError:
        print("error: cannot read test.csv")
        sys.exit(1)

    xtr = torch.tensor(d[:, :8])
    ytr = torch.tensor(d[:, 8]).long()
    xte = torch.tensor(t[:, :8])
    yte = torch.tensor(t[:, 8]).long()

    # standardize with the training statistics, applied to both sets
    mu = xtr.mean(dim=0)
    sd = xtr.std(dim=0)
    xtr = (xtr - mu) / sd
    xte = (xte - mu) / sd

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    n = xtr.shape[0]
    for e in range(30):
        perm = torch.randperm(n)
        total = 0.0
        n_batches = 0
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            xb = xtr[idx]
            yb = ytr[idx]
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            total = total + loss.item()
            n_batches = n_batches + 1
        print(f"epoch={e} loss={total / n_batches}")

    with torch.no_grad():
        logits = model(xte)
        acc = (logits.argmax(1) == yte).float().mean().item()
    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
