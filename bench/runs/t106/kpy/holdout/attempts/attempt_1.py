import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)

train = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1)

p = np.random.default_rng(0).permutation(len(train))
k = 640
tr_rows = train[p[:k]]
va_rows = train[p[k:]]

X_tr_np = tr_rows[:, 0:8]
y_tr_np = tr_rows[:, 8].astype(np.int64)
X_va_np = va_rows[:, 0:8]
y_va_np = va_rows[:, 8].astype(np.int64)
X_te_np = test[:, 0:8]
y_te_np = test[:, 8].astype(np.int64)

mean = X_tr_np.mean(axis=0)
std = X_tr_np.std(axis=0)
X_tr_np = (X_tr_np - mean) / std
X_va_np = (X_va_np - mean) / std
X_te_np = (X_te_np - mean) / std

X_tr = torch.tensor(X_tr_np, dtype=torch.float32)
y_tr = torch.tensor(y_tr_np, dtype=torch.long)
X_va = torch.tensor(X_va_np, dtype=torch.float32)
y_va = torch.tensor(y_va_np, dtype=torch.long)
X_te = torch.tensor(X_te_np, dtype=torch.float32)
y_te = torch.tensor(y_te_np, dtype=torch.long)

model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 3),
)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


def accuracy(X, y):
    model.eval()
    with torch.no_grad():
        preds = model(X).argmax(dim=1)
        return (preds == y).float().mean().item()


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

    val_acc = accuracy(X_va, y_va)
    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch
        best_state = {kk: v.clone() for kk, v in model.state_dict().items()}
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= 5:
            break

model.load_state_dict(best_state)
test_acc = accuracy(X_te, y_te)

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
