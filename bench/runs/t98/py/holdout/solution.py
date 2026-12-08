import copy
import csv

import torch
import torch.nn as nn


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [[float(v) for v in row] for row in reader if row]
    t = torch.tensor(rows, dtype=torch.float32)
    return t[:, :8], t[:, 8].long()


torch.manual_seed(0)
X_train_all, y_train_all = load("train.csv")
X_test, y_test = load("test.csv")

# No validation file is given: hold out 20% of train.csv (seeded) as the
# validation set used for early stopping; the model fits on the other 80%.
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(X_train_all), generator=g)
n_val = len(X_train_all) // 5
val_idx = perm[:n_val]
fit_idx = perm[n_val:]
X_fit, y_fit = X_train_all[fit_idx], y_train_all[fit_idx]
X_val, y_val = X_train_all[val_idx], y_train_all[val_idx]

# Standardize with statistics of the fitting portion only.
mean = X_fit.mean(dim=0)
std = X_fit.std(dim=0).clamp_min(1e-12)
X_fit = (X_fit - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()


def accuracy(X, y):
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(dim=1) == y).float().mean().item()


best_val = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0
for epoch in range(50):
    model.train()
    order = torch.randperm(len(X_fit), generator=g)
    for i in range(0, len(X_fit), 32):
        idx = order[i:i + 32]
        optimizer.zero_grad()
        loss = loss_fn(model(X_fit[idx]), y_fit[idx])
        loss.backward()
        optimizer.step()

    val_acc = accuracy(X_val, y_val)
    if val_acc > best_val:
        best_val = val_acc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= 5:
            break

model.load_state_dict(best_state)
test_acc = accuracy(X_test, y_test)
print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc:.4f}")
