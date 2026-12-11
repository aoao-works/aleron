import csv

import torch
import torch.nn as nn


def read_csv(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [[int(float(v)) for v in row] for row in reader if row]
    t = torch.tensor(rows, dtype=torch.long)
    return t[:, :16], t[:, 16]


def accuracy(model, X, y):
    with torch.no_grad():
        return (model(X).argmax(dim=1) == y).float().mean().item()


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.fc = nn.Linear(16, 3)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


def main():
    Xtr, ytr = read_csv("train.csv")
    Xte, yte = read_csv("test.csv")

    torch.manual_seed(0)
    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    loss_fn = nn.CrossEntropyLoss()

    n = Xtr.shape[0]
    for _ in range(20):
        perm = torch.randperm(n)
        for i in range(0, n, 50):
            idx = perm[i:i + 50]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

    print(f"test_acc={accuracy(model, Xte, yte)}")


main()
