import csv

import torch
import torch.nn as nn


def read_rows(path):
    xs, ys = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            vals = [int(float(v)) for v in row]
            xs.append(vals[:-1])
            ys.append(vals[-1])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


torch.manual_seed(0)
X_train, y_train = read_rows("train.csv")
X_test, y_test = read_rows("test.csv")


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.head = nn.Linear(16, 3)

    def forward(self, x):
        return self.head(self.emb(x).mean(dim=1))


model = Net()
opt = torch.optim.Adam(model.parameters(), lr=0.02)
loss_fn = nn.CrossEntropyLoss()

n = X_train.shape[0]
for _ in range(20):
    perm = torch.randperm(n)
    for i in range(0, n, 50):
        idx = perm[i:i + 50]
        opt.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    test_acc = (model(X_test).argmax(dim=1) == y_test).float().mean().item()
print(f"test_acc={test_acc:.6f}")
