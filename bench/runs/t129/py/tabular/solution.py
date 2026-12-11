import csv

import torch
import torch.nn as nn


def read_rows(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        return [row for row in reader if row]


train_rows = read_rows("train.csv")
test_rows = read_rows("test.csv")

Xtr = torch.tensor([[float(v) for v in r[:8]] for r in train_rows], dtype=torch.float32)
ytr = torch.tensor([int(float(r[-1])) for r in train_rows], dtype=torch.long)
Xte = torch.tensor([[float(v) for v in r[:8]] for r in test_rows], dtype=torch.float32)
yte = torch.tensor([int(float(r[-1])) for r in test_rows], dtype=torch.long)

# Standardize with training-set statistics.
mu = Xtr.mean(dim=0)
sd = Xtr.std(dim=0)
Xtr = (Xtr - mu) / sd
Xte = (Xte - mu) / sd

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(30):
    idx = torch.randperm(len(Xtr))
    total = 0.0
    batches = 0
    for i in range(0, len(Xtr), 32):
        b = idx[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[b]), ytr[b])
        loss.backward()
        opt.step()
        total += loss.item()
        batches += 1
    print(f"epoch={epoch} loss={total / batches}")

with torch.no_grad():
    pred = model(Xte).argmax(dim=1)
    acc = (pred == yte).float().mean().item()
print(f"test_acc={acc}")
