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

Xtr, ytr = load("train.csv")
Xte, yte = load("test.csv")

# Standardize with training statistics only.
mu = Xtr.mean(axis=0)
sd = Xtr.std(axis=0)
sd[sd == 0] = 1.0
Xtr = (Xtr - mu) / sd
Xte = (Xte - mu) / sd

Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
ytr_t = torch.tensor(ytr, dtype=torch.long)
Xte_t = torch.tensor(Xte, dtype=torch.float32)
yte_t = torch.tensor(yte, dtype=torch.long)

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()


def accuracy(net, X, y):
    with torch.no_grad():
        pred = net(X).argmax(dim=1)
        return (pred == y).float().mean().item()


n = Xtr_t.shape[0]
best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0

for epoch in range(50):
    model.train()
    perm = torch.randperm(n)
    for i in range(0, n, 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
        loss.backward()
        opt.step()

    # No validation file is given, so the monitored accuracy is training accuracy.
    model.eval()
    acc = accuracy(model, Xtr_t, ytr_t)
    if acc > best_acc:
        best_acc = acc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= 5:
            break

model.load_state_dict(best_state)
model.eval()
test_acc = accuracy(model, Xte_t, yte_t)

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc:.6f}")
