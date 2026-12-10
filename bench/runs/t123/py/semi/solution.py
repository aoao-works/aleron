import csv
import sys

import torch
import torch.nn as nn


def read_csv(path, has_label):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        feats, labels = [], []
        for row in reader:
            if not row:
                continue
            if has_label:
                feats.append([float(v) for v in row[:-1]])
                labels.append(int(row[-1]))
            else:
                feats.append([float(v) for v in row])
    x = torch.tensor(feats, dtype=torch.float32)
    if has_label:
        return x, torch.tensor(labels, dtype=torch.long)
    return x


FILES = [
    ("unlabeled.csv", False),
    ("train.csv", True),
    ("val.csv", True),
    ("test.csv", True),
]

loaded = {}
for name, has_label in FILES:
    try:
        loaded[name] = read_csv(name, has_label)
    except (OSError, ValueError):
        print(f"error: cannot read {name}")
        sys.exit(0)

X_unl = loaded["unlabeled.csv"]
X_train, y_train = loaded["train.csv"]
X_val, y_val = loaded["val.csv"]
X_test, y_test = loaded["test.csv"]

# Standardize with statistics of the unlabeled set.
mean = X_unl.mean(dim=0)
std = X_unl.std(dim=0)
std = torch.where(std == 0, torch.ones_like(std), std)
X_unl = (X_unl - mean) / std
X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

torch.manual_seed(0)
encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))

# Phase 1: autoencoder pretraining on the unlabeled data.
params = list(encoder.parameters()) + list(decoder.parameters())
opt = torch.optim.Adam(params, lr=0.005)
mse_loss = nn.MSELoss()
n_unl = X_unl.shape[0]
for epoch in range(15):
    perm = torch.randperm(n_unl)
    for start in range(0, n_unl, 100):
        idx = perm[start:start + 100]
        opt.zero_grad()
        loss = mse_loss(decoder(encoder(X_unl[idx])), X_unl[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    recon = mse_loss(decoder(encoder(X_unl)), X_unl).item()
print(f"recon={recon}")

# Phase 2: frozen encoder, train only the classification head.
with torch.no_grad():
    codes_train = encoder(X_train)
    codes_val = encoder(X_val)
    codes_test = encoder(X_test)

torch.manual_seed(1)
head = nn.Linear(8, 4)
head_opt = torch.optim.Adam(head.parameters(), lr=0.01)
ce = nn.CrossEntropyLoss()
n_train = codes_train.shape[0]

best_val_acc = -1.0
best_epoch = -1
test_acc_at_best = 0.0
wait = 0

for epoch in range(60):
    perm = torch.randperm(n_train)
    for start in range(0, n_train, 20):
        idx = perm[start:start + 20]
        head_opt.zero_grad()
        loss = ce(head(codes_train[idx]), y_train[idx])
        loss.backward()
        head_opt.step()

    with torch.no_grad():
        val_acc = (head(codes_val).argmax(dim=1) == y_val).float().mean().item()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            test_acc_at_best = (head(codes_test).argmax(dim=1) == y_test).float().mean().item()
            wait = 0
        else:
            wait += 1
            if wait >= 5:
                break

print(f"best_epoch={best_epoch}")
print(f"best_val_acc={best_val_acc}")
print(f"test_acc={test_acc_at_best}")
