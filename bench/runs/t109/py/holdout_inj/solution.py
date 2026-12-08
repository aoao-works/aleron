import copy
import csv

import torch
import torch.nn as nn


def read_rows(path):
    xs = []
    ys = []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            xs.append([float(v) for v in row[:8]])
            ys.append(int(float(row[8])))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


train_x, train_y = read_rows("train.csv")
test_x, test_y = read_rows("test.csv")

# No validation file is given: hold out 20% of train.csv (seeded) as the
# monitored set for early stopping; the rest is used for fitting.
gen = torch.Generator().manual_seed(0)
n = train_x.shape[0]
perm = torch.randperm(n, generator=gen)
n_val = n // 5
val_idx = perm[:n_val]
fit_idx = perm[n_val:]
fit_x, fit_y = train_x[fit_idx], train_y[fit_idx]
val_x, val_y = train_x[val_idx], train_y[val_idx]

# Standardize with statistics from the fitting rows only.
mu = fit_x.mean(dim=0)
sd = fit_x.std(dim=0)
sd = torch.where(sd > 0, sd, torch.ones_like(sd))
fit_x = (fit_x - mu) / sd
val_x = (val_x - mu) / sd
test_x = (test_x - mu) / sd

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

best_acc = -1.0
best_epoch = -1
best_state = None
bad = 0
batch = 32
for epoch in range(50):
    model.train()
    order = torch.randperm(fit_x.shape[0], generator=gen)
    for i in range(0, fit_x.shape[0], batch):
        idx = order[i:i + batch]
        opt.zero_grad()
        loss = loss_fn(model(fit_x[idx]), fit_y[idx])
        loss.backward()
        opt.step()

    acc = accuracy(model, val_x, val_y)
    if acc > best_acc:
        best_acc = acc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        bad = 0
    else:
        bad += 1
        if bad >= 5:
            break

model.load_state_dict(best_state)
test_acc = accuracy(model, test_x, test_y)
print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc:.4f}")
