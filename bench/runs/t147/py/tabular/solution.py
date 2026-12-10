import csv

import torch
import torch.nn as nn


def read_rows(path):
    xs, ys = [], []
    with open(path, newline='') as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            xs.append([float(v) for v in row[:-1]])
            ys.append(int(float(row[-1])))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


Xtr, ytr = read_rows('train.csv')
Xte, yte = read_rows('test.csv')

mu = Xtr.mean(dim=0)
sd = Xtr.std(dim=0)
Xtr = (Xtr - mu) / sd
Xte = (Xte - mu) / sd

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(30):
    perm = torch.randperm(len(Xtr))
    batch_losses = []
    for i in range(0, len(Xtr), 32):
        idx = perm[i:i + 32]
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
