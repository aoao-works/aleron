import copy
import csv

import numpy as np
import torch
import torch.nn as nn


def load(path):
    feats, labels = [], []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            feats.append([float(v) for v in row[:8]])
            labels.append(int(float(row[8])))
    return np.array(feats, dtype=np.float32), np.array(labels, dtype=np.int64)


SEED = 0
np.random.seed(SEED)
torch.manual_seed(SEED)

X_train_full, y_train_full = load("train.csv")
X_test, y_test = load("test.csv")

# No validation file is given: hold out 20% of train.csv as the monitored validation set.
perm = np.random.permutation(len(X_train_full))
n_val = int(round(0.2 * len(perm)))
val_idx = perm[:n_val]
tr_idx = perm[n_val:]
X_tr, y_tr = X_train_full[tr_idx], y_train_full[tr_idx]
X_val, y_val = X_train_full[val_idx], y_train_full[val_idx]

# Standardize using statistics of the training portion only.
mean = X_tr.mean(axis=0)
std = X_tr.std(axis=0)
std[std == 0] = 1.0
X_tr = (X_tr - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

X_tr_t = torch.tensor(X_tr)
y_tr_t = torch.tensor(y_tr)
X_val_t = torch.tensor(X_val)
y_val_t = torch.tensor(y_val)
X_test_t = torch.tensor(X_test)
y_test_t = torch.tensor(y_test)

model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 3),
)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


def accuracy(X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).float().mean().item()


MAX_EPOCHS = 50
PATIENCE = 5
BATCH = 32

best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0

for epoch in range(MAX_EPOCHS):
    model.train()
    order = torch.randperm(len(X_tr_t))
    for start in range(0, len(order), BATCH):
        idx = order[start:start + BATCH]
        optimizer.zero_grad()
        loss = criterion(model(X_tr_t[idx]), y_tr_t[idx])
        loss.backward()
        optimizer.step()

    val_acc = accuracy(X_val_t, y_val_t)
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
print(f"best_epoch={best_epoch}")
print(f"test_acc={accuracy(X_test_t, y_test_t)}")
