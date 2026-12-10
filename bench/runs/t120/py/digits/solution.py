import csv

import torch
import torch.nn as nn


def load_csv(path):
    pixels, labels = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            pixels.append([float(v) for v in row[:64]])
            labels.append(int(row[64]))
    X = torch.tensor(pixels, dtype=torch.float32).view(-1, 1, 8, 8)
    return X, torch.tensor(labels, dtype=torch.long)


Xtr, ytr = load_csv("train.csv")
Xte, yte = load_csv("test.csv")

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
batch = 64

for epoch in range(15):
    perm = torch.randperm(n)
    for start in range(0, n, batch):
        idx = perm[start:start + batch]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    test_acc = (model(Xte).argmax(dim=1) == yte).float().mean().item()
print(f"test_acc={test_acc}")
