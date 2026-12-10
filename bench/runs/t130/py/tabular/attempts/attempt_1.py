import csv

import torch
import torch.nn as nn


def read_csv(path, has_label):
    xs, ys = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            if has_label:
                xs.append([float(v) for v in row[:-1]])
                ys.append(int(float(row[-1])))
            else:
                xs.append([float(v) for v in row])
    X = torch.tensor(xs, dtype=torch.float32)
    y = torch.tensor(ys, dtype=torch.long) if has_label else None
    return X, y


X_train, y_train = read_csv("train.csv", True)
X_test, y_test = read_csv("test.csv", True)

mean = X_train.mean(dim=0)
std = X_train.std(dim=0)
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

n = X_train.shape[0]
for epoch in range(30):
    perm = torch.randperm(n)
    batch_losses = []
    for i in range(0, n, 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        opt.step()
        batch_losses.append(loss.item())
    epoch_loss = sum(batch_losses) / len(batch_losses)
    print(f"epoch={epoch} loss={epoch_loss:.6f}")

with torch.no_grad():
    test_acc = (model(X_test).argmax(dim=1) == y_test).float().mean().item()
print(f"test_acc={test_acc:.6f}")
