import csv
import copy
import os

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(0)
gen = torch.Generator().manual_seed(0)


def load(name):
    xs, ys = [], []
    with open(os.path.join(HERE, name), newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            xs.append([float(v) for v in row[:8]])
            ys.append(int(float(row[8])))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


X_all, y_all = load("train.csv")
X_test, y_test = load("test.csv")

# No validation file is given: hold out 20% of train.csv (stratified by class,
# fixed seed) as the validation set used for early stopping.
train_idx, val_idx = [], []
for c in range(3):
    idx = (y_all == c).nonzero(as_tuple=True)[0]
    perm = idx[torch.randperm(len(idx), generator=gen)]
    n_val = int(round(0.2 * len(perm)))
    val_idx.append(perm[:n_val])
    train_idx.append(perm[n_val:])
train_idx = torch.cat(train_idx)
val_idx = torch.cat(val_idx)

X_tr, y_tr = X_all[train_idx], y_all[train_idx]
X_val, y_val = X_all[val_idx], y_all[val_idx]

# Standardize with statistics from the training portion only.
mean = X_tr.mean(dim=0)
std = X_tr.std(dim=0, unbiased=False).clamp_min(1e-12)
X_tr = (X_tr - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


def accuracy(X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    model.train()
    return (pred == y).float().mean().item()


MAX_EPOCHS = 50
PATIENCE = 5
BATCH = 32

best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0
n_tr = X_tr.shape[0]

for epoch in range(MAX_EPOCHS):
    model.train()
    perm = torch.randperm(n_tr, generator=gen)
    for start in range(0, n_tr, BATCH):
        b = perm[start:start + BATCH]
        optimizer.zero_grad()
        loss = criterion(model(X_tr[b]), y_tr[b])
        loss.backward()
        optimizer.step()

    val_acc = accuracy(X_val, y_val)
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
test_acc = accuracy(X_test, y_test)
print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
