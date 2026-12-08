import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

d = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
t = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)
p = np.random.default_rng(0).permutation(len(d))
tr, va = d[p[:480]], d[p[480:]]                 # validation rows decide; test only reports
mu, sd = tr[:, :10].mean(0), tr[:, :10].std(0) + 1e-6


def xy(a):
    return torch.tensor((a[:, :10] - mu) / sd), torch.tensor(a[:, 10]).long()


x, y = xy(tr)
xv, yv = xy(va)
xt, yt = xy(t)
best = (-1.0, None, None, None)
for lr in (0.03, 0.003):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(0)
    for e in range(1, 41):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x) - 31, 32):
            b = perm[i:i + 32]
            opt.zero_grad()
            F.cross_entropy(m(x[b]), y[b]).backward()
            opt.step()
        with torch.no_grad():
            acc = (m(xv).argmax(1) == yv).float().mean().item()
        if acc > best[0]:
            best = (acc, lr, e, copy.deepcopy(m))
acc, lr, e, m = best
with torch.no_grad():
    ta = (m(xt).argmax(1) == yt).float().mean().item()
print(f"lr={lr}")
print(f"epochs={e}")
print(f"test_acc={ta}")
