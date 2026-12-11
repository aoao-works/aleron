import csv

import torch
import torch.nn as nn


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    rows = rows[1:]  # skip header
    data = [[int(float(v)) for v in r] for r in rows]
    X = torch.tensor([r[:16] for r in data], dtype=torch.long)
    y = torch.tensor([r[16] for r in data], dtype=torch.long)
    return X, y


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.out = nn.Linear(16, 3)

    def forward(self, x):
        return self.out(self.emb(x).mean(dim=1))


X_train, y_train = load("train.csv")
X_test, y_test = load("test.csv")

torch.manual_seed(0)
model = Net()
opt = torch.optim.Adam(model.parameters(), lr=0.02)
loss_fn = nn.CrossEntropyLoss()
n = X_train.shape[0]

for epoch in range(20):
    perm = torch.randperm(n)
    for i in range(0, n, 50):
        idx = perm[i:i + 50]
        opt.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    test_acc = (model(X_test).argmax(dim=1) == y_test).float().mean().item()
print(f"test_acc={test_acc}")
