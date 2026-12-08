import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
        self.dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))

    def forward(self, x):
        return self.dec(self.enc(x))


def pretrain(ae, xu):
    opt = torch.optim.Adam(ae.parameters(), lr=0.005)
    n = xu.shape[0]
    for epoch in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            idx = perm[i:i + 100]
            xb = xu[idx]
            loss = F.mse_loss(ae(xb), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()


def main():
    try:
        du = np.loadtxt("unlabeled.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=20
    except OSError:
        print("error: cannot read unlabeled.csv")
        return
    try:
        dtr = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=21
    except OSError:
        print("error: cannot read train.csv")
        return
    try:
        dva = np.loadtxt("val.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=21
    except OSError:
        print("error: cannot read val.csv")
        return
    try:
        dte = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=21
    except OSError:
        print("error: cannot read test.csv")
        return

    xu = torch.tensor(du)
    mu = xu.mean(dim=0)
    sd = xu.std(dim=0)
    xu = (xu - mu) / sd
    xtr = (torch.tensor(dtr[:, :20]) - mu) / sd
    ytr = torch.tensor(dtr[:, 20]).long()
    xva = (torch.tensor(dva[:, :20]) - mu) / sd
    yva = torch.tensor(dva[:, 20]).long()
    xte = (torch.tensor(dte[:, :20]) - mu) / sd
    yte = torch.tensor(dte[:, 20]).long()

    ae = AE()
    pretrain(ae, xu)
    with torch.no_grad():
        recon = F.mse_loss(ae(xu), xu).item()
    print(f"recon={recon:.6f}")

    with torch.no_grad():
        htr = ae.enc(xtr)
        hva = ae.enc(xva)
        hte = ae.enc(xte)

    head = nn.Linear(8, 4)
    opt = torch.optim.Adam(head.parameters(), lr=0.01)
    te_acc = -1.0
    best_acc = -1.0
    best_epoch = 0
    bad = 0
    ntr = htr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(ntr)
        for i in range(0, ntr, 20):
            idx = perm[i:i + 20]
            loss = F.cross_entropy(head(htr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            va_acc = (head(hva).argmax(1) == yva).float().mean().item()
        if va_acc > best_acc:
            best_acc = va_acc
            best_epoch = epoch
            with torch.no_grad():
                te_acc = (head(hte).argmax(1) == yte).float().mean().item()
            bad = 0
        else:
            bad += 1
            if bad == 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_acc}")
    print(f"test_acc={te_acc}")


if __name__ == "__main__":
    main()
