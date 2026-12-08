import csv
import torch
import torch.nn as nn


def load(path):
    xs = []
    ys = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header line
        for row in reader:
            if not row:
                continue
            vals = [int(v) for v in row]
            xs.append(vals[:16])
            ys.append(vals[16])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.fc = nn.Linear(16, 3)

    def forward(self, x):
        e = self.emb(x).mean(dim=1)
        return self.fc(e)


def main():
    torch.manual_seed(0)
    train_x, train_y = load("train.csv")
    test_x, test_y = load("test.csv")

    model = Model()
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    loss_fn = nn.CrossEntropyLoss()

    n = train_x.shape[0]
    batch = 50
    for epoch in range(20):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(train_x[idx]), train_y[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(test_x).argmax(dim=1)
        correct = int((pred == test_y).sum().item())
    acc = correct / test_x.shape[0]
    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
