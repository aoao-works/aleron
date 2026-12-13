import copy

import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    X = data[:, :8]
    y = data[:, 8].astype(np.int64)
    return X, y


# No validation file is given: hold out 20% of train.csv as the validation set
# used for early stopping. The rest is used for training.
X_all, y_all = load("train.csv")
X_test, y_test = load("test.csv")

rng = np.random.default_rng(0)
perm = rng.permutation(len(X_all))
n_val = 160
val_idx = perm[:n_val]
tr_idx = perm[n_val:]

X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
X_va, y_va = X_all[val_idx], y_all[val_idx]

# Standardize using statistics of the training portion only.
mu = X_tr.mean(axis=0)
sd = X_tr.std(axis=0)
sd[sd == 0] = 1.0


def to_tensor_x(X):
    return torch.tensor((X - mu) / sd, dtype=torch.float32)


def to_tensor_y(y):
    return torch.tensor(y, dtype=torch.long)


Xtr_t, ytr_t = to_tensor_x(X_tr), to_tensor_y(y_tr)
Xva_t, yva_t = to_tensor_x(X_va), to_tensor_y(y_va)
Xte_t, yte_t = to_tensor_x(X_test), to_tensor_y(y_test)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()


def accuracy(X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return int((pred == y).sum().item()) / len(y)


max_epochs = 50
patience = 5
batch_size = 32
n_train = Xtr_t.shape[0]

best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0

for epoch in range(max_epochs):
    model.train()
    order = torch.randperm(n_train)
    for start in range(0, n_train, batch_size):
        b = order[start:start + batch_size]
        optimizer.zero_grad()
        loss = loss_fn(model(Xtr_t[b]), ytr_t[b])
        loss.backward()
        optimizer.step()

    val_acc = accuracy(Xva_t, yva_t)
    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= patience:
            break

model.load_state_dict(best_state)
test_acc = accuracy(Xte_t, yte_t)

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
