import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64)
    x = torch.tensor(data[:, :16], dtype=torch.long)
    y = torch.tensor(data[:, 16], dtype=torch.long)
    return x, y


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.fc = nn.Linear(16, 3)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


def main():
    train_x, train_y = load("train.csv")
    test_x, test_y = load("test.csv")

    model = Model()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.02)

    n = train_x.shape[0]
    bs = 50
    for _ in range(20):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(train_x[idx]), train_y[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(test_x).argmax(dim=1)
        acc = (pred == test_y).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
