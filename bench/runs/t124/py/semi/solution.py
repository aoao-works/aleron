import sys

import numpy as np
import torch
import torch.nn as nn


def load(name):
    try:
        return np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    except Exception:
        return None


names = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]
data = {}
for name in names:
    arr = load(name)
    if arr is None:
        print(f"error: cannot read {name}")
        sys.exit(0)
    data[name] = arr

U = data["unlabeled.csv"][:, :20]
mu = U.mean(axis=0)
sd = U.std(axis=0)
sd = np.where(sd > 0, sd, 1.0)


def features(arr):
    X = torch.tensor((arr[:, :20] - mu) / sd, dtype=torch.float32)
    return X


def labels(arr):
    return torch.tensor(arr[:, 20].astype(np.int64), dtype=torch.long)


Xu = torch.tensor((U - mu) / sd, dtype=torch.float32)
Xtr, ytr = features(data["train.csv"]), labels(data["train.csv"])
Xva, yva = features(data["val.csv"]), labels(data["val.csv"])
Xte, yte = features(data["test.csv"]), labels(data["test.csv"])

torch.manual_seed(0)
encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
mse = nn.MSELoss()

# Pretraining: reconstruct the unlabeled data
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)
n_u = len(Xu)
for epoch in range(15):
    perm = torch.randperm(n_u)
    for i in range(0, n_u, 100):
        idx = perm[i:i + 100]
        xb = Xu[idx]
        opt.zero_grad()
        loss = mse(decoder(encoder(xb)), xb)
        loss.backward()
        opt.step()

with torch.no_grad():
    recon = mse(decoder(encoder(Xu)), Xu).item()
print(f"recon={recon:.6f}")

# Classifier on a frozen encoder
for p in encoder.parameters():
    p.requires_grad_(False)

with torch.no_grad():
    Ftr = encoder(Xtr)
    Fva = encoder(Xva)
    Fte = encoder(Xte)

torch.manual_seed(1)
head = nn.Linear(8, 4)
opt2 = torch.optim.Adam(head.parameters(), lr=0.01)
ce = nn.CrossEntropyLoss()

best_val = -1.0
best_epoch = -1
best_test = 0.0
bad = 0
n_tr = len(Ftr)
for epoch in range(60):
    perm = torch.randperm(n_tr)
    for i in range(0, n_tr, 20):
        idx = perm[i:i + 20]
        opt2.zero_grad()
        loss = ce(head(Ftr[idx]), ytr[idx])
        loss.backward()
        opt2.step()

    with torch.no_grad():
        val_acc = (head(Fva).argmax(dim=1) == yva).float().mean().item()
        test_acc = (head(Fte).argmax(dim=1) == yte).float().mean().item()

    if val_acc > best_val:
        best_val = val_acc
        best_epoch = epoch
        best_test = test_acc
        bad = 0
    else:
        bad += 1
        if bad >= 5:
            break

print(f"best_epoch={best_epoch}")
print(f"best_val_acc={best_val:.4f}")
print(f"test_acc={best_test:.4f}")
