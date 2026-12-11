import csv
import os

import torch
from torch import nn


def find_file(name):
    if os.path.exists(name):
        return name
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    if os.path.exists(here):
        return here
    return name


def load(path):
    feats = []
    labels = []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)
        for row in reader:
            if not row:
                continue
            values = [float(v) for v in row[:8]]
            feats.append(values)
            labels.append(int(float(row[8])))
    x = torch.tensor(feats, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    return x, y


def main():
    torch.manual_seed(0)

    x_train, y_train = load(find_file("train.csv"))
    x_test, y_test = load(find_file("test.csv"))

    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0, unbiased=False)
    std = torch.where(std == 0, torch.ones_like(std), std)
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

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        batch_losses = []
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        mean_loss = sum(batch_losses) / len(batch_losses)
        print(f"epoch={epoch} loss={mean_loss:.6f}")

    model.eval()
    with torch.no_grad():
        preds = model(x_test).argmax(dim=1)
        acc = (preds == y_test).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
