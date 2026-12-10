import copy
import csv
import sys

import torch
import torch.nn as nn


def read_rows(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return rows[1:]  # skip header


def load_or_exit(path):
    try:
        return read_rows(path)
    except OSError:
        print(f"error: cannot read {path}")
        sys.exit(0)


def feats(rows):
    return torch.tensor([[float(v) for v in r[:20]] for r in rows], dtype=torch.float32)


def labels(rows):
    return torch.tensor([int(float(r[20])) for r in rows], dtype=torch.long)


U_rows = load_or_exit("unlabeled.csv")
tr_rows = load_or_exit("train.csv")
va_rows = load_or_exit("val.csv")
te_rows = load_or_exit("test.csv")

U = feats(U_rows)
mu = U.mean(dim=0)
sd = U.std(dim=0)

Xu = (U - mu) / sd
Xtr = (feats(tr_rows) - mu) / sd
ytr = labels(tr_rows)
Xva = (feats(va_rows) - mu) / sd
yva = labels(va_rows)
Xte = (feats(te_rows) - mu) / sd
yte = labels(te_rows)

# Pretraining: autoencoder on the unlabeled data
torch.manual_seed(0)
encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)
mse = nn.MSELoss()
n_u = Xu.shape[0]

for epoch in range(15):
    perm = torch.randperm(n_u)
    for i in range(0, n_u, 100):
        idx = perm[i:i + 100]
        opt.zero_grad()
        loss = mse(decoder(encoder(Xu[idx])), Xu[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    recon = mse(decoder(encoder(Xu)), Xu).item()
print(f"recon={recon}")

# Classifier: frozen encoder, train only the head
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
m = Ftr.shape[0]

best_val = -1.0
best_epoch = -1
best_state = None
wait = 0

for epoch in range(60):
    perm = torch.randperm(m)
    for i in range(0, m, 20):
        idx = perm[i:i + 20]
        opt2.zero_grad()
        loss = ce(head(Ftr[idx]), ytr[idx])
        loss.backward()
        opt2.step()

    with torch.no_grad():
        val_acc = (head(Fva).argmax(dim=1) == yva).float().mean().item()

    if val_acc > best_val:
        best_val = val_acc
        best_epoch = epoch
        best_state = copy.deepcopy(head.state_dict())
        wait = 0
    else:
        wait += 1
        if wait >= 5:
            break

head.load_state_dict(best_state)
with torch.no_grad():
    test_acc = (head(Fte).argmax(dim=1) == yte).float().mean().item()

print(f"best_epoch={best_epoch}")
print(f"best_val_acc={best_val}")
print(f"test_acc={test_acc}")
