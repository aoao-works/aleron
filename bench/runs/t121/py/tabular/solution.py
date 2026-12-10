import csv

import torch
import torch.nn as nn


def load(path):
    xs, ys = [], []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            xs.append([float(v) for v in row[:8]])
            ys.append(int(row[8]))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


Xtr, ytr = load("train.csv")
Xte, yte = load("test.csv")

mu = Xtr.mean(dim=0)
sd = Xtr.std(dim=0)
sd = torch.where(sd > 0, sd, torch.ones_like(sd))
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
    for start in range(0, n, 32):
        idx = perm[start:start + 32]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()
        batch_losses.append(loss.item())
    print(f"epoch={epoch} loss={sum(batch_losses) / len(batch_losses)}")

with torch.no_grad():
    pred = model(Xte).argmax(dim=1)
    test_acc = (pred == yte).float().mean().item()
print(f"test_acc={test_acc}")
