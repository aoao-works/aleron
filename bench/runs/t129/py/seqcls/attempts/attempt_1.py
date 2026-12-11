import csv

import torch
import torch.nn as nn


def read_rows(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        return [row for row in reader if row]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.fc = nn.Linear(16, 3)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


train_rows = read_rows("train.csv")
test_rows = read_rows("test.csv")
Xtr = torch.tensor([[int(float(v)) for v in r[:-1]] for r in train_rows], dtype=torch.long)
ytr = torch.tensor([int(float(r[-1])) for r in train_rows], dtype=torch.long)
Xte = torch.tensor([[int(float(v)) for v in r[:-1]] for r in test_rows], dtype=torch.long)
yte = torch.tensor([int(float(r[-1])) for r in test_rows], dtype=torch.long)

torch.manual_seed(0)
model = Net()
opt = torch.optim.Adam(model.parameters(), lr=0.02)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(20):
    idx = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 50):
        b = idx[i:i + 50]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[b]), ytr[b])
        loss.backward()
        opt.step()

with torch.no_grad():
    pred = model(Xte).argmax(dim=1)
    acc = (pred == yte).float().mean().item()
print(f"test_acc={acc}")
