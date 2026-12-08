import csv

import torch
import torch.nn as nn


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    data = [[float(v) for v in r] for r in rows[1:]]
    x = torch.tensor([r[:10] for r in data], dtype=torch.float32)
    y = torch.tensor([int(r[10]) for r in data], dtype=torch.long)
    return x, y


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    model.train()
    return (pred == y).float().mean().item()


def train(x, y, lr, epochs, seed, xv=None, yv=None):
    # Trains for `epochs` epochs; if a validation set is given, returns the
    # validation accuracy after each epoch as well.
    torch.manual_seed(seed)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    n = x.shape[0]
    val_accs = []
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = lossf(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
        if xv is not None:
            val_accs.append(accuracy(model, xv, yv))
    return model, val_accs


x_train, y_train = load("train.csv")
x_test, y_test = load("test.csv")

# 1. Standardize with statistics from the training rows only.
mean = x_train.mean(dim=0)
std = x_train.std(dim=0)
std = torch.where(std > 0, std, torch.ones_like(std))
x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

# Hold out 120 training rows to choose the learning rate and epoch count.
gen = torch.Generator().manual_seed(0)
perm = torch.randperm(x_train.shape[0], generator=gen)
val_idx = perm[:120]
fit_idx = perm[120:]
x_fit, y_fit = x_train[fit_idx], y_train[fit_idx]
x_val, y_val = x_train[val_idx], y_train[val_idx]

# 3. Pick the learning rate and epoch count with the best validation accuracy.
best_acc = -1.0
best_lr = None
best_epochs = None
for lr in [0.03, 0.003]:
    _, val_accs = train(x_fit, y_fit, lr, 40, 0, x_val, y_val)
    for ep, acc in enumerate(val_accs, start=1):
        if acc > best_acc:
            best_acc = acc
            best_lr = lr
            best_epochs = ep

# Train on all training rows with the chosen settings and score on test.csv.
model, _ = train(x_train, y_train, best_lr, best_epochs, 0)
test_acc = accuracy(model, x_test, y_test)

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc:.4f}")
