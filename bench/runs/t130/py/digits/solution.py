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
    X = torch.tensor(xs, dtype=torch.float32).reshape(-1, 1, 8, 8)
    y = torch.tensor(ys, dtype=torch.long) if has_label else None
    return X, y


X_train, y_train = read_csv("train.csv", True)
X_test, y_test = read_csv("test.csv", True)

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
for _ in range(15):
    perm = torch.randperm(n)
    for i in range(0, n, 64):
        idx = perm[i:i + 64]
        opt.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    test_acc = (model(X_test).argmax(dim=1) == y_test).float().mean().item()
print(f"test_acc={test_acc:.6f}")
