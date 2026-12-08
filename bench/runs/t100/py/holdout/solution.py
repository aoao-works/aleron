import copy

import numpy as np
import torch
from torch import nn

torch.manual_seed(0)
np.random.seed(0)


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    X = data[:, :-1].astype(np.float32)
    y = data[:, -1].astype(np.int64)
    return X, y


Xtr, ytr = load("train.csv")
Xte, yte = load("test.csv")

mu = Xtr.mean(axis=0)
sd = Xtr.std(axis=0)
sd[sd == 0] = 1.0
Xtr = (Xtr - mu) / sd
Xte = (Xte - mu) / sd

Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
ytr_t = torch.tensor(ytr, dtype=torch.int64)
Xte_t = torch.tensor(Xte, dtype=torch.float32)
yte_t = torch.tensor(yte, dtype=torch.int64)

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()


def correct_count(m, X, y):
    with torch.no_grad():
        pred = m(X).argmax(dim=1)
        return int((pred == y).sum().item())


n = Xtr_t.shape[0]
best_correct = -1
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

    model.eval()
    correct = correct_count(model, Xtr_t, ytr_t)
    if correct > best_correct:
        best_correct = correct
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= 5:
            break

model.load_state_dict(best_state)
model.eval()
test_acc = correct_count(model, Xte_t, yte_t) / Xte_t.shape[0]

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
