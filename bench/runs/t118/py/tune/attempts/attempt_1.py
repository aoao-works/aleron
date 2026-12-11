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

# Hold out 20% of train.csv as validation for choosing lr and epochs.
perm = np.random.RandomState(0).permutation(len(X_all))
n_val = len(X_all) // 5
val_idx, fit_idx = perm[:n_val], perm[n_val:]
X_fit, y_fit = X_all[fit_idx], y_all[fit_idx]
X_val, y_val = X_all[val_idx], y_all[val_idx]

mean = X_fit.mean(axis=0)
std = X_fit.std(axis=0)
std[std == 0] = 1.0
X_fit = torch.from_numpy((X_fit - mean) / std)
X_val = torch.from_numpy((X_val - mean) / std)
X_test = torch.from_numpy((X_test - mean) / std)
y_fit = torch.from_numpy(y_fit)
y_val = torch.from_numpy(y_val)
y_test = torch.from_numpy(y_test)

loss_fn = nn.CrossEntropyLoss()
MAX_EPOCHS = 40

best_val = -1.0
best_lr = None
best_epochs = None
best_state = None

for lr in [0.03, 0.003]:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(0)
    for e in range(1, MAX_EPOCHS + 1):
        order = torch.randperm(len(X_fit), generator=gen)
        for i in range(0, len(X_fit), 32):
            idx = order[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(X_fit[idx]), y_fit[idx])
            loss.backward()
            opt.step()
        val_acc = accuracy(model, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_lr = lr
            best_epochs = e
            best_state = copy.deepcopy(model.state_dict())

# Rebuild the chosen model and report its accuracy on test.csv.
model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
model.load_state_dict(best_state)
print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={accuracy(model, X_test, y_test)}")
