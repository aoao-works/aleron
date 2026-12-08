import copy

import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    X = data[:, :8]
    y = data[:, 8].astype(np.int64)
    return X, y


Xtr, ytr = load("train.csv")
Xte, yte = load("test.csv")

# No validation file is given: hold out 160 of the 800 training rows as the
# validation set that early stopping monitors.
perm = np.random.default_rng(0).permutation(len(Xtr))
val_idx = perm[:160]
fit_idx = perm[160:]
Xfit, yfit = Xtr[fit_idx], ytr[fit_idx]
Xval, yval = Xtr[val_idx], ytr[val_idx]

# Standardize with statistics from the fitting rows only.
mean = Xfit.mean(axis=0)
std = Xfit.std(axis=0)
Xfit = (Xfit - mean) / std
Xval = (Xval - mean) / std
Xte = (Xte - mean) / std

Xfit_t = torch.tensor(Xfit, dtype=torch.float32)
yfit_t = torch.tensor(yfit, dtype=torch.long)
Xval_t = torch.tensor(Xval, dtype=torch.float32)
yval_t = torch.tensor(yval, dtype=torch.long)
Xte_t = torch.tensor(Xte, dtype=torch.float32)
yte_t = torch.tensor(yte, dtype=torch.long)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


def accuracy(X, y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).float().mean().item()


n_fit = len(Xfit_t)
best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0

for epoch in range(50):
    order = torch.randperm(n_fit)
    for start in range(0, n_fit, 32):
        idx = order[start:start + 32]
        optimizer.zero_grad()
        loss = loss_fn(model(Xfit_t[idx]), yfit_t[idx])
        loss.backward()
        optimizer.step()

    val_acc = accuracy(Xval_t, yval_t)
    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs == 5:
            break

model.load_state_dict(best_state)
test_acc = accuracy(Xte_t, yte_t)

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
