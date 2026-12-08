import copy

import numpy as np
import torch
import torch.nn as nn

TRAIN = "train.csv"
TEST = "test.csv"

train = np.loadtxt(TRAIN, delimiter=",", skiprows=1, ndmin=2)
test = np.loadtxt(TEST, delimiter=",", skiprows=1, ndmin=2)

X_train = train[:, :8]
y_train = train[:, 8].astype(np.int64)
X_test = test[:, :8]
y_test = test[:, 8].astype(np.int64)

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

Xtr = torch.tensor(X_train, dtype=torch.float32)
ytr = torch.tensor(y_train)
Xte = torch.tensor(X_test, dtype=torch.float32)
yte = torch.tensor(y_test)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

n = Xtr.shape[0]
best_acc = -1.0
best_epoch = -1
best_state = None
bad = 0

for epoch in range(50):
    perm = torch.randperm(n)
    for start in range(0, n, 32):
        idx = perm[start:start + 32]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (model(Xtr).argmax(dim=1) == ytr).float().mean().item()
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
with torch.no_grad():
    test_acc = (model(Xte).argmax(dim=1) == yte).float().mean().item()

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
