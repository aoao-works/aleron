import csv

import torch
import torch.nn as nn


def read_rows(path):
    xs, ys = [], []
    with open(path, newline='') as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            vals = [int(float(v)) for v in row]
            xs.append(vals[:-1])
            ys.append(vals[-1])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


class SeqNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.fc = nn.Linear(16, 3)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


Xtr, ytr = read_rows('train.csv')
Xte, yte = read_rows('test.csv')

torch.manual_seed(0)
model = SeqNet()
opt = torch.optim.Adam(model.parameters(), lr=0.02)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(20):
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 50):
        idx = perm[i:i + 50]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    pred = model(Xte).argmax(dim=1)
    test_acc = (pred == yte).float().mean().item()
print(f"test_acc={test_acc}")
