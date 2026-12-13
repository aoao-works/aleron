import copy
import csv

import torch
import torch.nn as nn


def load(path):
    xs, ys = [], []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            xs.append([float(v) for v in row[:8]])
            ys.append(int(float(row[8])))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


torch.manual_seed(0)

X_train_all, y_train_all = load("train.csv")
X_test, y_test = load("test.csv")

# No validation file is given: hold out 20% of train.csv (fixed seed) as the
# validation set used for early stopping.
gen = torch.Generator().manual_seed(12345)
perm = torch.randperm(X_train_all.shape[0], generator=gen)
n_val = X_train_all.shape[0] // 5
val_idx = perm[:n_val]
tr_idx = perm[n_val:]
X_tr, y_tr = X_train_all[tr_idx], y_train_all[tr_idx]
X_val, y_val = X_train_all[val_idx], y_train_all[val_idx]

# Standardize using statistics of the training part only (no leakage).
mean = X_tr.mean(dim=0)
std = X_tr.std(dim=0, unbiased=False).clamp_min(1e-12)
X_tr = (X_tr - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

BATCH = 32
MAX_EPOCHS = 50
PATIENCE = 5

best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0

for epoch in range(MAX_EPOCHS):
    model.train()
    order = torch.randperm(X_tr.shape[0])
    for start in range(0, X_tr.shape[0], BATCH):
        idx = order[start:start + BATCH]
        optimizer.zero_grad()
        loss = criterion(model(X_tr[idx]), y_tr[idx])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_acc = (model(X_val).argmax(dim=1) == y_val).float().mean().item()

    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    test_acc = (model(X_test).argmax(dim=1) == y_test).float().mean().item()

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc:.4f}")
