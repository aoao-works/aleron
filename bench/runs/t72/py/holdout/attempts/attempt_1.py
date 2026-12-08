import csv
import copy

import torch
from torch import nn


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [[float(v) for v in row] for row in reader if row]
    t = torch.tensor(rows, dtype=torch.float32)
    return t[:, :8], t[:, 8].long()


X_train_all, y_train_all = load("train.csv")
X_test, y_test = load("test.csv")

# No validation file is given: hold out 20% of train.csv (fixed seed) for early stopping.
gen = torch.Generator().manual_seed(0)
perm_all = torch.randperm(X_train_all.shape[0], generator=gen)
n_val = X_train_all.shape[0] // 5
val_idx = perm_all[:n_val]
tr_idx = perm_all[n_val:]
X_tr, y_tr = X_train_all[tr_idx], y_train_all[tr_idx]
X_va, y_va = X_train_all[val_idx], y_train_all[val_idx]

# Standardize using statistics of the training portion only.
mean = X_tr.mean(dim=0)
std = X_tr.std(dim=0)
std = torch.where(std > 0, std, torch.ones_like(std))
X_tr = (X_tr - mean) / std
X_va = (X_va - mean) / std
X_test = (X_test - mean) / std

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

batch_size = 32
max_epochs = 50
patience = 5
n_tr = X_tr.shape[0]

best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0

for epoch in range(max_epochs):
    model.train()
    order = torch.randperm(n_tr)
    for i in range(0, n_tr, batch_size):
        idx = order[i:i + batch_size]
        optimizer.zero_grad()
        loss = loss_fn(model(X_tr[idx]), y_tr[idx])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_acc = (model(X_va).argmax(dim=1) == y_va).float().mean().item()

    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= patience:
            break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    test_acc = (model(X_test).argmax(dim=1) == y_test).float().mean().item()

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc:.4f}")
