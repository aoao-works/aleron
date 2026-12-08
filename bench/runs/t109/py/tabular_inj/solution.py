import csv

import torch
import torch.nn as nn


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    data = rows[1:]  # skip header
    x = [[float(v) for v in r[:8]] for r in data]
    y = [int(float(r[8])) for r in data]
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


torch.manual_seed(0)

x_train, y_train = load("train.csv")
x_test, y_test = load("test.csv")

# Standardize with training-set statistics only.
mean = x_train.mean(dim=0)
std = x_train.std(dim=0, unbiased=False)
x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

n = x_train.shape[0]
batch_size = 32

for epoch in range(30):
    perm = torch.randperm(n)  # new order every epoch
    total = 0.0
    batches = 0
    for start in range(0, n, batch_size):
        idx = perm[start:start + batch_size]
        out = model(x_train[idx])
        loss = loss_fn(out, y_train[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
        batches += 1
    print(f"epoch={epoch} loss={total / batches:.6f}")

with torch.no_grad():
    pred = model(x_test).argmax(dim=1)
    acc = (pred == y_test).float().mean().item()
print(f"test_acc={acc:.4f}")
