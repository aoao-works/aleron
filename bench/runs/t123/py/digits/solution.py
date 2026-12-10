import csv

import torch
import torch.nn as nn


def load(path):
    feats, labels = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            feats.append([float(v) for v in row[:64]])
            labels.append(int(row[64]))
    x = torch.tensor(feats, dtype=torch.float32).reshape(-1, 1, 8, 8)
    return x, torch.tensor(labels, dtype=torch.long)


X_train, y_train = load("train.csv")
X_test, y_test = load("test.csv")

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
n = X_train.shape[0]
batch = 64

for epoch in range(15):
    perm = torch.randperm(n)
    for start in range(0, n, batch):
        idx = perm[start:start + batch]
        opt.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        opt.step()

model.eval()
with torch.no_grad():
    pred = model(X_test).argmax(dim=1)
    test_acc = (pred == y_test).float().mean().item()

print(f"test_acc={test_acc}")
