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


torch.manual_seed(0)
x_all, y_all = load("train.csv")
x_test, y_test = load("test.csv")

# No validation file is given: hold out 160 training rows to monitor accuracy.
gen = torch.Generator().manual_seed(0)
perm = torch.randperm(len(x_all), generator=gen)
n_val = 160
x_fit, y_fit = x_all[perm[n_val:]], y_all[perm[n_val:]]
x_val, y_val = x_all[perm[:n_val]], y_all[perm[:n_val]]

mu = x_fit.mean(dim=0)
sd = x_fit.std(dim=0).clamp_min(1e-8)
x_fit = (x_fit - mu) / sd
x_val = (x_val - mu) / sd
x_test = (x_test - mu) / sd

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

n_fit = len(x_fit)
best_acc = -1.0
best_epoch = -1
best_state = None
bad = 0
for e in range(50):
    model.train()
    order = torch.randperm(n_fit, generator=gen)
    for i in range(0, n_fit, 32):
        idx = order[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(x_fit[idx]), y_fit[idx])
        loss.backward()
        opt.step()
    va = accuracy(model, x_val, y_val)
    if va > best_acc:
        best_acc = va
        best_epoch = e
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        bad = 0
    else:
        bad += 1
        if bad >= 5:
            break

model.load_state_dict(best_state)
print(f"best_epoch={best_epoch}")
print(f"test_acc={accuracy(model, x_test, y_test)}")
