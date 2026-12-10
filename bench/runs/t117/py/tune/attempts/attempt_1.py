import csv

import torch
from torch import nn


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [r for r in reader if r]
    x = torch.tensor([[float(v) for v in r[:-1]] for r in rows], dtype=torch.float32)
    y = torch.tensor([int(float(r[-1])) for r in rows], dtype=torch.long)
    return x, y


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(dim=1) == y).float().mean().item()


def make_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def train(x, y, lr, epochs, gen, eval_set=None):
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x), generator=gen)
        for i in range(0, len(x), 32):
            idx = order[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
        if eval_set is not None:
            history.append(accuracy(model, *eval_set))
    return model, history


x_all, y_all = load("train.csv")
x_test, y_test = load("test.csv")

mu = x_all.mean(dim=0)
sd = x_all.std(dim=0).clamp_min(1e-8)
x_all = (x_all - mu) / sd
x_test = (x_test - mu) / sd

# Select (lr, epochs) on a validation split carved out of the training data.
split = torch.Generator().manual_seed(0)
perm = torch.randperm(len(x_all), generator=split)
n_val = 120
x_fit, y_fit = x_all[perm[n_val:]], y_all[perm[n_val:]]
x_val, y_val = x_all[perm[:n_val]], y_all[perm[:n_val]]

best_acc = -1.0
best_lr = None
best_epochs = None
for lr in (0.03, 0.003):
    gen = torch.Generator().manual_seed(1)
    _, history = train(x_fit, y_fit, lr, 40, gen, eval_set=(x_val, y_val))
    for e, acc in enumerate(history, start=1):
        if acc > best_acc:
            best_acc = acc
            best_lr = lr
            best_epochs = e

# Retrain on all training data with the chosen settings and evaluate on test.
gen = torch.Generator().manual_seed(2)
model, _ = train(x_all, y_all, best_lr, best_epochs, gen)
print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={accuracy(model, x_test, y_test)}")
