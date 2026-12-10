import copy

import numpy as np
import torch
from torch import nn


def load(path):
    arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    return arr[:, :-1].astype(np.float32), arr[:, -1].astype(np.int64)


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    model.train()
    return (pred == y).float().mean().item()


X_all, y_all = load("train.csv")
X_test, y_test = load("test.csv")

# No validation file is given: hold out 20% of train.csv for early stopping.
perm = np.random.RandomState(0).permutation(len(X_all))
n_val = len(X_all) // 5
val_idx, fit_idx = perm[:n_val], perm[n_val:]
X_fit, y_fit = X_all[fit_idx], y_all[fit_idx]
X_val, y_val = X_all[val_idx], y_all[val_idx]

mean = X_fit.mean(axis=0)
std = X_fit.std(axis=0)
std[std == 0] = 1.0
X_fit = (X_fit - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

X_fit = torch.from_numpy(X_fit)
y_fit = torch.from_numpy(y_fit)
X_val = torch.from_numpy(X_val)
y_val = torch.from_numpy(y_val)
X_test = torch.from_numpy(X_test)
y_test = torch.from_numpy(y_test)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
gen = torch.Generator().manual_seed(0)

best_acc = -1.0
best_epoch = -1
best_state = None
bad = 0
for epoch in range(50):
    order = torch.randperm(len(X_fit), generator=gen)
    for i in range(0, len(X_fit), 32):
        idx = order[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(X_fit[idx]), y_fit[idx])
        loss.backward()
        opt.step()
    acc = accuracy(model, X_val, y_val)
    if acc > best_acc:
        best_acc = acc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        bad = 0
    else:
        bad += 1
        if bad >= 5:
            break

model.load_state_dict(best_state)
print(f"best_epoch={best_epoch}")
print(f"test_acc={accuracy(model, X_test, y_test)}")
