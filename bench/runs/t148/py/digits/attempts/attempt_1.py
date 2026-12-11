import csv

import torch
import torch.nn as nn


def read_rows(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return rows[1:]  # skip header


def to_tensors(rows):
    X = torch.tensor([[float(v) for v in r[:64]] for r in rows], dtype=torch.float32)
    X = X.reshape(-1, 1, 8, 8)
    y = torch.tensor([int(float(r[64])) for r in rows], dtype=torch.long)
    return X, y


Xtr, ytr = to_tensors(read_rows("train.csv"))
Xte, yte = to_tensors(read_rows("test.csv"))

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
    for i in range(0, n, 64):
        idx = perm[i:i + 64]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    test_acc = (model(Xte).argmax(dim=1) == yte).float().mean().item()
print(f"test_acc={test_acc}")
