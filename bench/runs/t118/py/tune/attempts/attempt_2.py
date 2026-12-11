import numpy as np
import torch
from torch import nn


def load(path):
    arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    return arr[:, :-1].astype(np.float32), arr[:, -1].astype(np.int64)


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    model.train()
    return (pred == y).float().mean().item()


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def train_epochs(X, y, lr, n_epochs, seed, on_epoch=None):
    """Train for n_epochs; on_epoch(e, model) is called after each epoch e (1-based)."""
    torch.manual_seed(seed)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    for e in range(1, n_epochs + 1):
        order = torch.randperm(len(X), generator=gen)
        for i in range(0, len(X), 32):
            idx = order[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
        if on_epoch is not None:
            on_epoch(e, model)
    return model


X_train, y_train = load("train.csv")
X_test, y_test = load("test.csv")

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1.0
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std
X_train_t = torch.from_numpy(X_train)
y_train_t = torch.from_numpy(y_train)
X_test_t = torch.from_numpy(X_test)
y_test_t = torch.from_numpy(y_test)

LRS = [0.03, 0.003]
MAX_EPOCHS = 40
K = 5

# 5-fold cross-validation on train.csv: average validation accuracy per (lr, epoch).
folds = np.array_split(np.random.RandomState(0).permutation(len(X_train)), K)
cv_sum = {lr: np.zeros(MAX_EPOCHS) for lr in LRS}
for lr in LRS:
    for k in range(K):
        val_idx = folds[k]
        fit_idx = np.concatenate([folds[j] for j in range(K) if j != k])
        Xf = torch.from_numpy(X_train[fit_idx])
        yf = torch.from_numpy(y_train[fit_idx])
        Xv = torch.from_numpy(X_train[val_idx])
        yv = torch.from_numpy(y_train[val_idx])

        def record(e, model, Xv=Xv, yv=yv, lr=lr):
            cv_sum[lr][e - 1] += accuracy(model, Xv, yv)

        train_epochs(Xf, yf, lr, MAX_EPOCHS, seed=k, on_epoch=record)

best_lr = None
best_epochs = None
best_cv = -1.0
for lr in LRS:
    mean_acc = cv_sum[lr] / K
    for e in range(1, MAX_EPOCHS + 1):
        if mean_acc[e - 1] > best_cv:
            best_cv = mean_acc[e - 1]
            best_lr = lr
            best_epochs = e

# Retrain on all of train.csv with the chosen settings and report test accuracy.
final = train_epochs(X_train_t, y_train_t, best_lr, best_epochs, seed=0)
print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={accuracy(final, X_test_t, y_test_t)}")
