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
            xs.append([float(v) for v in row[:64]])
            ys.append(int(row[64]))
    x = torch.tensor(xs, dtype=torch.float32).reshape(-1, 1, 8, 8)
    return x, torch.tensor(ys, dtype=torch.long)


Xtr, ytr = load("train.csv")
Xte, yte = load("test.csv")

torch.manual_seed(0)
model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(8, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(16 * 2 * 2, 4),
)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

n = Xtr.shape[0]
for epoch in range(15):
    perm = torch.randperm(n)
    for start in range(0, n, 64):
        idx = perm[start:start + 64]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    pred = model(Xte).argmax(dim=1)
    test_acc = (pred == yte).float().mean().item()
print(f"test_acc={test_acc}")
