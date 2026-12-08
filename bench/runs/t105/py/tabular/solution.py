import csv

import torch
import torch.nn as nn


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header line
        rows = [r for r in reader if r]
    x = [[float(v) for v in r[:8]] for r in rows]
    y = [int(float(r[8])) for r in rows]
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def main():
    torch.manual_seed(0)
    x_train, y_train = load("train.csv")
    x_test, y_test = load("test.csv")

    # Standardize with training-set statistics only.
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    n = x_train.shape[0]
    batch_size = 32
    for epoch in range(30):
        model.train()
        perm = torch.randperm(n)
        batch_losses = []
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        epoch_loss = sum(batch_losses) / len(batch_losses)
        print(f"epoch={epoch} loss={epoch_loss:.6f}")

    model.eval()
    with torch.no_grad():
        pred = model(x_test).argmax(dim=1)
        acc = (pred == y_test).float().mean().item()
    print(f"test_acc={acc:.6f}")


if __name__ == "__main__":
    main()
