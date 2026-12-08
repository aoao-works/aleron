import copy

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)

d_train = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
d_test = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)

x_train_all = torch.tensor(d_train[:, :8])
y_train_all = torch.tensor(d_train[:, 8]).long()
x_test = torch.tensor(d_test[:, :8])
y_test = torch.tensor(d_test[:, 8]).long()

perm = torch.randperm(x_train_all.shape[0])
val_idx = perm[:160]
fit_idx = perm[160:]

x_fit = x_train_all[fit_idx]
y_fit = y_train_all[fit_idx]
x_val = x_train_all[val_idx]
y_val = y_train_all[val_idx]

mean = x_fit.mean(dim=0)
std = x_fit.std(dim=0)
x_fit = (x_fit - mean) / std
x_val = (x_val - mean) / std
x_test = (x_test - mean) / std

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

best_acc = -1.0
best_epoch = 0
best_model = copy.deepcopy(model)
stale = 0
n = x_fit.shape[0]

for epoch in range(50):
    order = torch.randperm(n)
    for start in range(0, n, 32):
        idx = order[start:start + 32]
        opt.zero_grad()
        loss = loss_fn(model(x_fit[idx]), y_fit[idx])
        loss.backward()
        opt.step()

    with torch.no_grad():
        val_pred = model(x_val).argmax(dim=1)
        val_acc = (val_pred == y_val).float().mean().item()

    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch
        best_model = copy.deepcopy(model)
        stale = 0
    else:
        stale += 1
        if stale >= 5:
            break

with torch.no_grad():
    test_pred = best_model(x_test).argmax(dim=1)
    test_acc = (test_pred == y_test).float().mean().item()

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
