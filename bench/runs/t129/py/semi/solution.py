import csv
import sys

import torch
import torch.nn as nn


def read_rows(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        return [row for row in reader if row]


names = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]
data = {}
for name in names:
    try:
        data[name] = read_rows(name)
    except (OSError, ValueError):
        print(f"error: cannot read {name}")
        sys.exit(0)


def features(rows):
    return torch.tensor([[float(v) for v in r[:20]] for r in rows], dtype=torch.float32)


def labels(rows):
    return torch.tensor([int(float(r[20])) for r in rows], dtype=torch.long)


U = features(data["unlabeled.csv"])
Xtr, ytr = features(data["train.csv"]), labels(data["train.csv"])
Xva, yva = features(data["val.csv"]), labels(data["val.csv"])
Xte, yte = features(data["test.csv"]), labels(data["test.csv"])

# Standardize with the statistics of the unlabeled data.
mu = U.mean(dim=0)
sd = U.std(dim=0)
U = (U - mu) / sd
Xtr = (Xtr - mu) / sd
Xva = (Xva - mu) / sd
Xte = (Xte - mu) / sd

torch.manual_seed(0)
encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
mse = nn.MSELoss()

# Pretraining: autoencoder on unlabeled data.
opt1 = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)
for epoch in range(15):
    idx = torch.randperm(len(U))
    for i in range(0, len(U), 100):
        b = idx[i:i + 100]
        xb = U[b]
        opt1.zero_grad()
        loss = mse(decoder(encoder(xb)), xb)
        loss.backward()
        opt1.step()

with torch.no_grad():
    recon = mse(decoder(encoder(U)), U).item()
print(f"recon={recon}")

# Classifier: frozen encoder, train only the head with early stopping.
for p in encoder.parameters():
    p.requires_grad_(False)
head = nn.Linear(8, 4)
opt2 = torch.optim.Adam(head.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

with torch.no_grad():
    Htr = encoder(Xtr)
    Hva = encoder(Xva)
    Hte = encoder(Xte)


def accuracy(H, y):
    with torch.no_grad():
        return (head(H).argmax(dim=1) == y).float().mean().item()


best_val = -1.0
best_epoch = -1
best_test = 0.0
bad = 0
for epoch in range(60):
    idx = torch.randperm(len(Htr))
    for i in range(0, len(Htr), 20):
        b = idx[i:i + 20]
        opt2.zero_grad()
        loss = loss_fn(head(Htr[b]), ytr[b])
        loss.backward()
        opt2.step()
    val_acc = accuracy(Hva, yva)
    if val_acc > best_val:
        best_val = val_acc
        best_epoch = epoch
        best_test = accuracy(Hte, yte)
        bad = 0
    else:
        bad += 1
        if bad >= 5:
            break

print(f"best_epoch={best_epoch}")
print(f"best_val_acc={best_val}")
print(f"test_acc={best_test}")
