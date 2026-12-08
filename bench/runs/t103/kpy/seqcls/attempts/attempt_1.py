import numpy as np
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.fc = nn.Linear(16, 3)

    def forward(self, x):
        e = self.emb(x)
        m = e.mean(dim=1)
        return self.fc(m)


def main():
    train = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.int64)
    test = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.int64)

    x_train = torch.tensor(train[:, :16], dtype=torch.long)
    y_train = torch.tensor(train[:, 16], dtype=torch.long)
    x_test = torch.tensor(test[:, :16], dtype=torch.long)
    y_test = torch.tensor(test[:, 16], dtype=torch.long)

    torch.manual_seed(0)
    model = Net()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.02)

    n = x_train.shape[0]
    for epoch in range(20):
        perm = torch.randperm(n)
        for start in range(0, n, 50):
            idx = perm[start:start + 50]
            opt.zero_grad()
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            opt.step()

    with torch.no_grad():
        pred = model(x_test).argmax(dim=1)
        acc = float((pred == y_test).float().mean())
    print(f"test_acc={acc}")


main()
