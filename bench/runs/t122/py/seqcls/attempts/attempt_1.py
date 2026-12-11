import csv
import random

import torch
import torch.nn as nn


def load(path):
    xs, ys = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            vals = [int(v) for v in row]
            xs.append(vals[:16])
            ys.append(vals[16])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


Xtr, ytr = load("train.csv")
Xte, yte = load("test.csv")

torch.manual_seed(0)
random.seed(0)
emb = nn.Embedding(40, 16)
head = nn.Linear(16, 3)
params = list(emb.parameters()) + list(head.parameters())
opt = torch.optim.Adam(params, lr=0.02)
loss_fn = nn.CrossEntropyLoss()


def forward(x):
    return head(emb(x).mean(dim=1))


n = Xtr.shape[0]
for epoch in range(20):
    perm = torch.randperm(n)
    for start in range(0, n, 50):
        idx = perm[start:start + 50]
        opt.zero_grad()
        loss = loss_fn(forward(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    pred = forward(Xte).argmax(dim=1)
    test_acc = (pred == yte).float().mean().item()
print(f"test_acc={test_acc}")
