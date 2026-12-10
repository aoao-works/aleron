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

Xtr = torch.tensor([[float(v) for v in r[:64]] for r in train_rows], dtype=torch.float32)
Xtr = Xtr.reshape(-1, 1, 8, 8)
ytr = torch.tensor([int(float(r[-1])) for r in train_rows], dtype=torch.long)
Xte = torch.tensor([[float(v) for v in r[:64]] for r in test_rows], dtype=torch.float32)
Xte = Xte.reshape(-1, 1, 8, 8)
yte = torch.tensor([int(float(r[-1])) for r in test_rows], dtype=torch.long)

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

for epoch in range(15):
    idx = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 64):
        b = idx[i:i + 64]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[b]), ytr[b])
        loss.backward()
        opt.step()

with torch.no_grad():
    pred = model(Xte).argmax(dim=1)
    acc = (pred == yte).float().mean().item()
print(f"test_acc={acc}")
