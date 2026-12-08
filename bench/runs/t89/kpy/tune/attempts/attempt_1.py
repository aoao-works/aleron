import numpy as np
import torch
from torch import nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    X = torch.tensor(data[:, :10], dtype=torch.float32)
    y = torch.tensor(data[:, 10].astype(np.int64))
    return X, y


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
        return (pred == y).float().mean().item()


def run(lr, X_train, y_train, X_val, y_val, X_test, y_test, max_epochs):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = X_train.shape[0]
    best_val = -1.0
    best_epochs = 0
    best_test = 0.0
    for epoch in range(max_epochs):
        perm = torch.randperm(n)
        for start in range(0, n, 32):
            idx = perm[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(X_train[idx]), y_train[idx])
            loss.backward()
            opt.step()
        val_acc = accuracy(model, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_epochs = epoch + 1
            best_test = accuracy(model, X_test, y_test)
    return best_val, best_epochs, best_test


X_all, y_all = load("train.csv")
X_test, y_test = load("test.csv")

torch.manual_seed(0)
order = torch.randperm(X_all.shape[0])
X_all = X_all[order]
y_all = y_all[order]

mean = X_all.mean(dim=0)
std = X_all.std(dim=0)
X_all = (X_all - mean) / std
X_test = (X_test - mean) / std

X_train = X_all[:480]
y_train = y_all[:480]
X_val = X_all[480:]
y_val = y_all[480:]

max_epochs = 40

val_a, epochs_a, test_a = run(0.03, X_train, y_train, X_val, y_val, X_test, y_test, max_epochs)
val_b, epochs_b, test_b = run(0.003, X_train, y_train, X_val, y_val, X_test, y_test, max_epochs)

best_lr = 0.03
best_epochs = epochs_a
best_test = test_a
if val_b > val_a:
    best_lr = 0.003
    best_epochs = epochs_b
    best_test = test_b

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={best_test:.4f}")
