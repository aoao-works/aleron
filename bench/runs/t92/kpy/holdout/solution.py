import copy

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)

train = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1)

X_all = train[:, :8]
y_all = train[:, 8].astype(np.int64)
X_test_np = test[:, :8]
y_test_np = test[:, 8].astype(np.int64)

mean = X_all.mean(axis=0)
std = X_all.std(axis=0)
X_all = (X_all - mean) / std
X_test_np = (X_test_np - mean) / std

X_all_t = torch.tensor(X_all, dtype=torch.float32)
y_all_t = torch.tensor(y_all, dtype=torch.int64)
X_test_t = torch.tensor(X_test_np, dtype=torch.float32)
y_test_t = torch.tensor(y_test_np, dtype=torch.int64)

perm_split = torch.randperm(800)
tr_idx = perm_split[:640]
va_idx = perm_split[640:]

X_tr = X_all_t[tr_idx]
y_tr = y_all_t[tr_idx]
X_va = X_all_t[va_idx]
y_va = y_all_t[va_idx]

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0

for epoch in range(50):
    model.train()
    perm = torch.randperm(640)
    for start in range(0, 640, 32):
        idx = perm[start:start + 32]
        opt.zero_grad()
        out = model(X_tr[idx])
        loss = loss_fn(out, y_tr[idx])
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        va_pred = model(X_va).argmax(dim=1)
        val_acc = (va_pred == y_va).float().mean().item()

    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= 5:
            break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    te_pred = model(X_test_t).argmax(dim=1)
    test_acc = (te_pred == y_test_t).float().mean().item()

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
