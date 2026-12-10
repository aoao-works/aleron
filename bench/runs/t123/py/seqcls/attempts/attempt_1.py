import csv

import torch
import torch.nn as nn


def load(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            values = [int(v) for v in row]
            rows.append((values[:16], values[16]))
    xs = torch.tensor([r[0] for r in rows], dtype=torch.long)
    ys = torch.tensor([r[1] for r in rows], dtype=torch.long)
    return xs, ys


X_train, y_train = load("train.csv")
X_test, y_test = load("test.csv")

torch.manual_seed(0)


class SeqNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.head = nn.Linear(16, 3)

    def forward(self, x):
        return self.head(self.emb(x).mean(dim=1))


model = SeqNet()
opt = torch.optim.Adam(model.parameters(), lr=0.02)
loss_fn = nn.CrossEntropyLoss()
n = X_train.shape[0]
batch = 50

for epoch in range(20):
    perm = torch.randperm(n)
    for start in range(0, n, batch):
        idx = perm[start:start + batch]
        opt.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    pred = model(X_test).argmax(dim=1)
    test_acc = (pred == y_test).float().mean().item()

print(f"test_acc={test_acc}")
