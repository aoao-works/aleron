import csv

import torch
from torch import nn


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [r for r in reader if r]
    data = [[float(v) for v in r] for r in rows]
    x = torch.tensor([r[:8] for r in data], dtype=torch.float32)
    y = torch.tensor([int(r[8]) for r in data], dtype=torch.long)
    return x, y


def main():
    torch.manual_seed(0)

    x_train, y_train = load("train.csv")
    x_test, y_test = load("test.csv")

    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0, unbiased=False)
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    model = nn.Sequential(
        nn.Linear(8, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    n = x_train.shape[0]
    batch_size = 32
    epochs = 30

    for e in range(epochs):
        order = torch.randperm(n)
        batch_losses = []
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        epoch_loss = sum(batch_losses) / len(batch_losses)
        print(f"epoch={e} loss={epoch_loss:.6f}")

    with torch.no_grad():
        preds = model(x_test).argmax(dim=1)
        acc = (preds == y_test).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
