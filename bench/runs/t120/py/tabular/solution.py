import csv

import torch
import torch.nn as nn


def load_csv(path):
    feats, labels = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            feats.append([float(v) for v in row[:8]])
            labels.append(int(row[8]))
    return torch.tensor(feats, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)


Xtr, ytr = load_csv("train.csv")
Xte, yte = load_csv("test.csv")

mu = Xtr.mean(dim=0)
sd = Xtr.std(dim=0).clamp_min(1e-8)
Xtr = (Xtr - mu) / sd
Xte = (Xte - mu) / sd

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
n = Xtr.shape[0]
batch = 32

for epoch in range(30):
    perm = torch.randperm(n)
    batch_losses = []
    for start in range(0, n, batch):
        idx = perm[start:start + batch]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()
        batch_losses.append(loss.item())
    print(f"epoch={epoch} loss={sum(batch_losses) / len(batch_losses)}")

with torch.no_grad():
    test_acc = (model(Xte).argmax(dim=1) == yte).float().mean().item()
print(f"test_acc={test_acc}")
