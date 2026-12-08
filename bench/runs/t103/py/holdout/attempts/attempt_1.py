import copy

import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    x = data[:, :8]
    y = data[:, 8].astype(np.int64)
    return x, y


torch.manual_seed(0)
np.random.seed(0)

x_train, y_train = load("train.csv")
x_test, y_test = load("test.csv")

mean = x_train.mean(axis=0)
std = x_train.std(axis=0)
std[std == 0] = 1.0
x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

X_tr = torch.tensor(x_train, dtype=torch.float32)
y_tr = torch.tensor(y_train, dtype=torch.long)
X_te = torch.tensor(x_test, dtype=torch.float32)
y_te = torch.tensor(y_test, dtype=torch.long)

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()


def accuracy(X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
        return (pred == y).float().mean().item()


n = X_tr.shape[0]
best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0

for epoch in range(50):
    model.train()
    perm = torch.randperm(n)
    for start in range(0, n, 32):
        idx = perm[start:start + 32]
        optimizer.zero_grad()
        loss = loss_fn(model(X_tr[idx]), y_tr[idx])
        loss.backward()
        optimizer.step()

    monitored = accuracy(X_tr, y_tr)
    if monitored > best_acc:
        best_acc = monitored
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= 5:
            break

model.load_state_dict(best_state)
print(f"best_epoch={best_epoch}")
print(f"test_acc={accuracy(X_te, y_te)}")
