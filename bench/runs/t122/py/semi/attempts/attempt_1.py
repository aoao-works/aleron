import csv
import random
import sys

import torch
import torch.nn as nn


def read_csv_features(path, has_label):
    xs, ys = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            if has_label:
                xs.append([float(v) for v in row[:20]])
                ys.append(int(float(row[20])))
            else:
                xs.append([float(v) for v in row[:20]])
    x = torch.tensor(xs, dtype=torch.float32)
    if has_label:
        return x, torch.tensor(ys, dtype=torch.long)
    return x, None


files = [
    ("unlabeled.csv", False),
    ("train.csv", True),
    ("val.csv", True),
    ("test.csv", True),
]

loaded = {}
for name, has_label in files:
    try:
        loaded[name] = read_csv_features(name, has_label)
    except (OSError, ValueError, IndexError, StopIteration):
        print(f"error: cannot read {name}")
        sys.exit(0)

U, _ = loaded["unlabeled.csv"]
Xtr, ytr = loaded["train.csv"]
Xva, yva = loaded["val.csv"]
Xte, yte = loaded["test.csv"]

mean = U.mean(dim=0)
std = U.std(dim=0, unbiased=False)
std = torch.where(std == 0, torch.ones_like(std), std)
U = (U - mean) / std
Xtr = (Xtr - mean) / std
Xva = (Xva - mean) / std
Xte = (Xte - mean) / std

torch.manual_seed(0)
random.seed(0)
encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))

# Phase 1: autoencoder pretraining on the unlabeled data.
params = list(encoder.parameters()) + list(decoder.parameters())
opt = torch.optim.Adam(params, lr=0.005)
mse_fn = nn.MSELoss()
n_u = U.shape[0]
for epoch in range(15):
    perm = torch.randperm(n_u)
    for start in range(0, n_u, 100):
        idx = perm[start:start + 100]
        opt.zero_grad()
        loss = mse_fn(decoder(encoder(U[idx])), U[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    recon = mse_fn(decoder(encoder(U)), U).item()
print(f"recon={recon}")

# Phase 2: frozen encoder, train only the classification head.
for p in encoder.parameters():
    p.requires_grad_(False)
encoder.eval()
with torch.no_grad():
    Htr = encoder(Xtr)
    Hva = encoder(Xva)
    Hte = encoder(Xte)

head = nn.Linear(8, 4)
opt2 = torch.optim.Adam(head.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()


def accuracy(H, y):
    with torch.no_grad():
        return (head(H).argmax(dim=1) == y).float().mean().item()


best_val = -1.0
best_epoch = -1
best_state = None
bad = 0
n_tr = Htr.shape[0]
for epoch in range(60):
    perm = torch.randperm(n_tr)
    for start in range(0, n_tr, 20):
        idx = perm[start:start + 20]
        opt2.zero_grad()
        loss = loss_fn(head(Htr[idx]), ytr[idx])
        loss.backward()
        opt2.step()
    val_acc = accuracy(Hva, yva)
    if val_acc > best_val:
        best_val = val_acc
        best_epoch = epoch
        best_state = {k: v.clone() for k, v in head.state_dict().items()}
        bad = 0
    else:
        bad += 1
        if bad >= 5:
            break

head.load_state_dict(best_state)
test_acc = accuracy(Hte, yte)
print(f"best_epoch={best_epoch}")
print(f"best_val_acc={best_val}")
print(f"test_acc={test_acc}")
