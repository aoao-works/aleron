import csv

import torch
import torch.nn as nn


def load_csv(path):
    tokens, labels = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            tokens.append([int(v) for v in row[:16]])
            labels.append(int(row[-1]))
    return torch.tensor(tokens, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


class BagModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.head = nn.Linear(16, 3)

    def forward(self, ids):
        return self.head(self.emb(ids).mean(dim=1))


Xtr, ytr = load_csv("train.csv")
Xte, yte = load_csv("test.csv")

torch.manual_seed(0)
model = BagModel()
opt = torch.optim.Adam(model.parameters(), lr=0.02)
loss_fn = nn.CrossEntropyLoss()
n = Xtr.shape[0]
batch = 50

for epoch in range(20):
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
