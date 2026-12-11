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
            feats.append([float(v) for v in row[:-1]])
            labels.append(int(row[-1]))
    return torch.tensor(feats, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)


X_train, y_train = load("train.csv")
X_test, y_test = load("test.csv")

# Standardize with training-set statistics.
mean = X_train.mean(dim=0)
std = X_train.std(dim=0)
std = torch.where(std == 0, torch.ones_like(std), std)
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
n = X_train.shape[0]
batch = 32

for epoch in range(30):
    perm = torch.randperm(n)
    batch_losses = []
    for start in range(0, n, batch):
        idx = perm[start:start + batch]
        opt.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        opt.step()
        batch_losses.append(loss.item())
    epoch_loss = sum(batch_losses) / len(batch_losses)
    print(f"epoch={epoch} loss={epoch_loss}")

with torch.no_grad():
    pred = model(X_test).argmax(dim=1)
    test_acc = (pred == y_test).float().mean().item()

print(f"test_acc={test_acc}")
