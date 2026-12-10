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
            xs.append([float(v) for v in row[:64]])
            ys.append(int(float(row[-1])))
    x = torch.tensor(xs, dtype=torch.float32).reshape(-1, 1, 8, 8)
    y = torch.tensor(ys, dtype=torch.long)
    return x, y


def build_model():
    return nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 2 * 2, 4),
    )


def main():
    torch.manual_seed(0)

    train_x, train_y = load("train.csv")
    test_x, test_y = load("test.csv")

    model = build_model()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    n = train_x.shape[0]
    batch_size = 64
    epochs = 15

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            if idx.numel() == 0:
                continue
            optimizer.zero_grad()
            logits = model(train_x[idx])
            loss = loss_fn(logits, train_y[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(test_x).argmax(dim=1)
        correct = (preds == test_y).sum().item()
    acc = correct / test_y.shape[0]
    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
