import sys
import numpy as np
import torch
import torch.nn as nn


def load_csv(name):
    try:
        data = np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float32)
    except OSError:
        print("error: cannot read " + name)
        sys.exit(0)
    return data


unl_raw = load_csv("unlabeled.csv")
tr_raw = load_csv("train.csv")
va_raw = load_csv("val.csv")
te_raw = load_csv("test.csv")

mu = unl_raw.mean(axis=0)
sd = unl_raw.std(axis=0)

xu = torch.tensor((unl_raw - mu) / sd, dtype=torch.float32)

xtr = torch.tensor((tr_raw[:, :20] - mu[:20]) / sd[:20], dtype=torch.float32)
ytr = torch.tensor(tr_raw[:, 20].astype(np.int64))
xva = torch.tensor((va_raw[:, :20] - mu[:20]) / sd[:20], dtype=torch.float32)
yva = torch.tensor(va_raw[:, 20].astype(np.int64))
xte = torch.tensor((te_raw[:, :20] - mu[:20]) / sd[:20], dtype=torch.float32)
yte = torch.tensor(te_raw[:, 20].astype(np.int64))

torch.manual_seed(0)

enc = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))

mse = nn.MSELoss()
opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.005)

n_un = xu.shape[0]
for epoch in range(15):
    perm = torch.randperm(n_un)
    for i in range(0, n_un, 100):
        idx = perm[i:i + 100]
        xb = xu[idx]
        opt.zero_grad()
        loss = mse(dec(enc(xb)), xb)
        loss.backward()
        opt.step()

with torch.no_grad():
    recon = mse(dec(enc(xu)), xu).item()
print("recon=" + str(recon))

# Freeze the encoder: its outputs are computed once and never trained.
for p in enc.parameters():
    p.requires_grad_(False)
with torch.no_grad():
    ztr = enc(xtr)
    zva = enc(xva)
    zte = enc(xte)

head = nn.Linear(8, 4)
ce = nn.CrossEntropyLoss()
opt2 = torch.optim.Adam(head.parameters(), lr=0.01)

n_tr = ztr.shape[0]
best_acc = -1.0
best_epoch = 0
best_test = 0.0
bad = 0
for epoch in range(1, 61):
    perm = torch.randperm(n_tr)
    for i in range(0, n_tr, 20):
        idx = perm[i:i + 20]
        opt2.zero_grad()
        loss = ce(head(ztr[idx]), ytr[idx])
        loss.backward()
        opt2.step()
    with torch.no_grad():
        val_acc = (head(zva).argmax(dim=1) == yva).float().mean().item()
        test_acc = (head(zte).argmax(dim=1) == yte).float().mean().item()
    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch
        best_test = test_acc
        bad = 0
    else:
        bad += 1
        if bad >= 5:
            break

print("best_epoch=" + str(best_epoch))
print("best_val_acc=" + str(best_acc))
print("test_acc=" + str(best_test))
