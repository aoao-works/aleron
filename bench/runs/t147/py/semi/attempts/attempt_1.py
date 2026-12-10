import csv
import sys

import torch
import torch.nn as nn


def read_rows(path, has_label):
    xs, ys = [], []
    with open(path, newline='') as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            if has_label:
                xs.append([float(v) for v in row[:-1]])
                ys.append(int(float(row[-1])))
            else:
                xs.append([float(v) for v in row])
    x = torch.tensor(xs, dtype=torch.float32)
    y = torch.tensor(ys, dtype=torch.long) if has_label else None
    return x, y


data = {}
for name in ['unlabeled.csv', 'train.csv', 'val.csv', 'test.csv']:
    try:
        data[name] = read_rows(name, name != 'unlabeled.csv')
    except OSError:
        print(f"error: cannot read {name}")
        sys.exit(0)

U, _ = data['unlabeled.csv']
Xtr, ytr = data['train.csv']
Xva, yva = data['val.csv']
Xte, yte = data['test.csv']

mu = U.mean(dim=0)
sd = U.std(dim=0) + 1e-8
U = (U - mu) / sd
Xtr = (Xtr - mu) / sd
Xva = (Xva - mu) / sd
Xte = (Xte - mu) / sd

torch.manual_seed(0)
encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
mse = nn.MSELoss()

# Pretraining: autoencoder on the unlabeled data
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)
N = U.shape[0]
for epoch in range(15):
    perm = torch.randperm(N)
    for i in range(0, N, 100):
        xb = U[perm[i:i + 100]]
        opt.zero_grad()
        loss = mse(decoder(encoder(xb)), xb)
        loss.backward()
        opt.step()

with torch.no_grad():
    recon = mse(decoder(encoder(U)), U).item()
print(f"recon={recon}")

# Freeze the encoder and precompute its features
for p in encoder.parameters():
    p.requires_grad_(False)
with torch.no_grad():
    Ftr = encoder(Xtr)
    Fva = encoder(Xva)
    Fte = encoder(Xte)

head = nn.Linear(8, 4)
head_opt = torch.optim.Adam(head.parameters(), lr=0.01)
ce = nn.CrossEntropyLoss()

best_val = -1.0
best_epoch = -1
best_test = 0.0
bad_epochs = 0
for epoch in range(60):
    perm = torch.randperm(Ftr.shape[0])
    for i in range(0, Ftr.shape[0], 20):
        idx = perm[i:i + 20]
        head_opt.zero_grad()
        loss = ce(head(Ftr[idx]), ytr[idx])
        loss.backward()
        head_opt.step()

    with torch.no_grad():
        val_acc = (head(Fva).argmax(dim=1) == yva).float().mean().item()
        test_acc = (head(Fte).argmax(dim=1) == yte).float().mean().item()

    if val_acc > best_val:
        best_val = val_acc
        best_epoch = epoch
        best_test = test_acc
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= 5:
            break

print(f"best_epoch={best_epoch}")
print(f"best_val_acc={best_val}")
print(f"test_acc={best_test}")
