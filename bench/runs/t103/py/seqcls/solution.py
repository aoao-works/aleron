import csv
import torch
from torch import nn


def load(path):
    xs, ys = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            vals = [int(v) for v in row]
            xs.append(vals[:16])
            ys.append(vals[16])
    x = torch.tensor(xs, dtype=torch.long)
    y = torch.tensor(ys, dtype=torch.long)
    return x, y


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.fc = nn.Linear(16, 3)

    def forward(self, x):
        h = self.emb(x).mean(dim=1)
        return self.fc(h)


def main():
    torch.manual_seed(0)
    train_x, train_y = load("train.csv")
    test_x, test_y = load("test.csv")

    model = Model()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.02)

    n = train_x.shape[0]
    batch = 50
    epochs = 20
    for _ in range(epochs):
        perm = torch.randperm(n)
        model.train()
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            opt.zero_grad()
            loss = loss_fn(model(train_x[idx]), train_y[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(test_x).argmax(dim=1)
        acc = (preds == test_y).float().mean().item()

    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
