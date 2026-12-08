import csv

import torch
import torch.nn as nn
import torch.nn.functional as F


def load(path):
    xs, ys = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header line
        for row in reader:
            if not row or all(not c.strip() for c in row):
                continue
            xs.append([float(v) for v in row[:64]])
            ys.append(int(float(row[-1])))
    X = torch.tensor(xs, dtype=torch.float32).reshape(-1, 1, 8, 8)
    y = torch.tensor(ys, dtype=torch.long)
    return X, y


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.fc = nn.Linear(16 * 2 * 2, 4)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  # 8x8 -> 4x4
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)  # 4x4 -> 2x2
        return self.fc(x.flatten(1))


def main():
    torch.manual_seed(0)
    train_X, train_y = load("train.csv")
    test_X, test_y = load("test.csv")

    model = Net()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    n = train_X.shape[0]
    batch = 64

    model.train()
    for _ in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(train_X[idx]), train_y[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(test_X).argmax(dim=1)
    acc = (pred == test_y).float().mean().item()
    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
