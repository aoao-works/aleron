import numpy as np
import torch
from torch import nn


def load(path):
    arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    return arr[:, :10], arr[:, 10].astype(np.int64)


def train(X, y, lr, epochs, seed, X_val=None, y_val=None):
    """Train Linear(10,128)-ReLU-Linear(128,3) with Adam; return model and per-epoch val accuracy."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.int64)
    n = Xt.shape[0]
    val_accs = []
    for _ in range(epochs):
        order = torch.randperm(n)
        for i in range(0, n, 32):
            idx = order[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        if X_val is not None:
            val_accs.append(accuracy(model, X_val, y_val))
    return model, val_accs


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model(torch.tensor(X, dtype=torch.float32)).argmax(dim=1).numpy()
    return float((pred == y).mean())


MAX_EPOCHS = 40
LRS = [0.03, 0.003]

X_all, y_all = load("train.csv")
X_test, y_test = load("test.csv")

# Standardize with statistics of the training rows only.
mu = X_all.mean(axis=0)
sd = X_all.std(axis=0)
sd[sd == 0] = 1.0
X_all = (X_all - mu) / sd
X_test = (X_test - mu) / sd

# Hold out 120 training rows (fixed permutation) to choose lr and epochs.
rng = np.random.default_rng(0)
perm = rng.permutation(len(X_all))
va_idx = perm[:120]
tr_idx = perm[120:]
X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
X_va, y_va = X_all[va_idx], y_all[va_idx]

best_lr = None
best_epochs = None
best_val = -1.0
for lr in LRS:
    _, val_accs = train(X_tr, y_tr, lr, MAX_EPOCHS, seed=1, X_val=X_va, y_val=y_va)
    for e, acc in enumerate(val_accs, start=1):
        # Strictly greater keeps the earliest epoch count (and first lr) on ties.
        if acc > best_val:
            best_val = acc
            best_lr = lr
            best_epochs = e

# Final model: train on all training rows with the chosen settings.
final_model, _ = train(X_all, y_all, best_lr, best_epochs, seed=2)
test_acc = accuracy(final_model, X_test, y_test)

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc:.4f}")
