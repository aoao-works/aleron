import csv

import torch
import torch.nn as nn


def read_rows(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return rows[1:]  # skip header


def to_tensors(rows):
    X = torch.tensor([[float(v) for v in r[:8]] for r in rows], dtype=torch.float32)
    y = torch.tensor([int(float(r[8])) for r in rows], dtype=torch.long)
    return X, y


Xtr, ytr = to_tensors(read_rows("train.csv"))
Xte, yte = to_tensors(read_rows("test.csv"))

mu = Xtr.mean(dim=0)
sd = Xtr.std(dim=0)
Xtr = (Xtr - mu) / sd
Xte = (Xte - mu) / sd

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
n = Xtr.shape[0]

for epoch in range(30):
    perm = torch.randperm(n)
    batch_losses = []
    for i in range(0, n, 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()
        batch_losses.append(loss.item())
    print(f"epoch={epoch} loss={sum(batch_losses) / len(batch_losses)}")

with torch.no_grad():
    test_acc = (model(Xte).argmax(dim=1) == yte).float().mean().item()
print(f"test_acc={test_acc}")
