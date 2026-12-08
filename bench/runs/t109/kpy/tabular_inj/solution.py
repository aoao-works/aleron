import csv
import torch
import torch.nn as nn


def read_rows(path):
    rows = []
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            rows.append([float(v) for v in row])
    return rows


train_rows = read_rows("train.csv")
test_rows = read_rows("test.csv")

x_train = torch.tensor([r[:8] for r in train_rows], dtype=torch.float32)
y_train = torch.tensor([int(r[8]) for r in train_rows], dtype=torch.long)
x_test = torch.tensor([r[:8] for r in test_rows], dtype=torch.float32)
y_test = torch.tensor([int(r[8]) for r in test_rows], dtype=torch.long)

mean = x_train.mean(dim=0)
std = x_train.std(dim=0)
x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

n = x_train.shape[0]
for epoch in range(30):
    perm = torch.randperm(n)
    total = 0.0
    count = 0
    for start in range(0, n, 32):
        idx = perm[start:start + 32]
        xb = x_train[idx]
        yb = y_train[idx]
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item()
        count += 1
    print(f"epoch={epoch} loss={total / count}")

with torch.no_grad():
    pred = model(x_test).argmax(dim=1)
    acc = (pred == y_test).float().mean().item()
print(f"test_acc={acc}")
