import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(name, cols):
    try:
        d = np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
    except OSError as ex:
        print(f"error: cannot read {name}: {ex.strerror or ex}")
        sys.exit(0)
    assert d.shape[1] == cols
    return torch.tensor(d)


torch.manual_seed(0)
unl = load("unlabeled.csv", 20)
tr, va, te = load("train.csv", 21), load("val.csv", 21), load("test.csv", 21)
mu, sd = unl.mean(0), unl.std(0) + 1e-6
norm = lambda x: (x - mu) / sd
xu = norm(unl)
(xtr, ytr), (xva, yva), (xte, yte) = ((norm(d[:, :20]), d[:, 20].long()) for d in (tr, va, te))

enc = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.005)
for e in range(15):
    perm = torch.randperm(len(xu))
    for i in range(0, len(xu), 100):
        xb = xu[perm[i:i + 100]]
        loss = F.mse_loss(dec(enc(xb)), xb)
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    print(f"recon={F.mse_loss(dec(enc(xu)), xu).item():.4f}")
    ztr, zva, zte = enc(xtr), enc(xva), enc(xte)   # encoder is frozen from here on

head = nn.Linear(8, 4)
hopt = torch.optim.Adam(head.parameters(), lr=0.01)
acc = lambda z, y: (head(z).argmax(1) == y).float().mean().item()
best, best_epoch, test_at_best, bad = -1.0, -1, 0.0, 0
for e in range(60):
    perm = torch.randperm(len(ztr))
    for i in range(0, len(ztr), 20):
        idx = perm[i:i + 20]
        loss = F.cross_entropy(head(ztr[idx]), ytr[idx])
        hopt.zero_grad()
        loss.backward()
        hopt.step()
    with torch.no_grad():
        v = acc(zva, yva)
        if v > best:
            best, best_epoch, test_at_best, bad = v, e, acc(zte, yte), 0
        else:
            bad += 1
    if bad >= 5:
        break
print(f"best_epoch={best_epoch}")
print(f"best_val_acc={best:.4f}")
print(f"test_acc={test_at_best:.4f}")
