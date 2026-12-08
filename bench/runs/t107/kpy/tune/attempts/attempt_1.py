import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    X = data[:, :10]
    y = data[:, 10].astype(np.int64)
    return X, y


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).float().mean().item()


def train(X, y, lr, epochs, Xe, ye):
    torch.manual_seed(0)
    model = make_model()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = X.shape[0]
    accs = []
    for epoch in range(epochs):
        order = torch.randperm(n)
        for start in range(0, n, 32):
            idx = order[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
        accs.append(accuracy(model, Xe, ye))
    return model, accs


Xtr, ytr = load("train.csv")
Xte, yte = load("test.csv")

mean = Xtr.mean(axis=0)
std = Xtr.std(axis=0)
Xtr = (Xtr - mean) / std
Xte = (Xte - mean) / std

Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
ytr_t = torch.tensor(ytr, dtype=torch.int64)
Xte_t = torch.tensor(Xte, dtype=torch.float32)
yte_t = torch.tensor(yte, dtype=torch.int64)

# Hold out 120 training rows to choose the learning rate and the number of epochs.
perm = np.random.RandomState(0).permutation(Xtr.shape[0])
val_idx = perm[:120]
fit_idx = perm[120:]
Xfit = torch.tensor(Xtr[fit_idx], dtype=torch.float32)
yfit = torch.tensor(ytr[fit_idx], dtype=torch.int64)
Xval = torch.tensor(Xtr[val_idx], dtype=torch.float32)
yval = torch.tensor(ytr[val_idx], dtype=torch.int64)

best_lr = 0.03
best_epochs = 1
best_acc = -1.0
for lr in (0.03, 0.003):
    _, accs = train(Xfit, yfit, lr, 40, Xval, yval)
    for e in range(40):
        if accs[e] > best_acc:
            best_acc = accs[e]
            best_lr = lr
            best_epochs = e + 1

# Retrain on all training rows with the chosen settings and score on test.
model, _ = train(Xtr_t, ytr_t, best_lr, best_epochs, Xte_t, yte_t)
test_acc = accuracy(model, Xte_t, yte_t)

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc:.4f}")
