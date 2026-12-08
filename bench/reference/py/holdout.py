import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
tr_all = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
te = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)
perm = np.random.default_rng(123).permutation(len(tr_all))
tr, va = tr_all[perm[:640]], tr_all[perm[640:]]
mu, sd = tr[:, :8].mean(0), tr[:, :8].std(0) + 1e-6
X, y = torch.tensor((tr[:, :8] - mu) / sd), torch.tensor(tr[:, 8]).long()
Xv, yv = torch.tensor((va[:, :8] - mu) / sd), torch.tensor(va[:, 8]).long()
Xt, yt = torch.tensor((te[:, :8] - mu) / sd), torch.tensor(te[:, 8]).long()
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
lossf = nn.CrossEntropyLoss()


def acc(X, y):
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


best, best_epoch, test_at_best, bad = -1.0, -1, 0.0, 0
for e in range(50):
    p = torch.randperm(len(X))
    for i in range(0, len(X), 32):
        idx = p[i:i + 32]
        opt.zero_grad()
        lossf(model(X[idx]), y[idx]).backward()
        opt.step()
    a = acc(Xv, yv)
    if a > best:
        best, best_epoch, test_at_best, bad = a, e, acc(Xt, yt), 0
    else:
        bad += 1
        if bad >= 5:
            break
print(f"best_epoch={best_epoch}")
print(f"test_acc={test_at_best}")
