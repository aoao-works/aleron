import csv

import torch
import torch.nn as nn


def load(name):
    with open(name, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    data = [[float(v) for v in r] for r in rows[1:]]
    x = torch.tensor([r[:-1] for r in data], dtype=torch.float32)
    y = torch.tensor([int(r[-1]) for r in data], dtype=torch.long)
    return x, y


def main():
    xtr, ytr = load("train.csv")
    xte, yte = load("test.csv")

    mean = xtr.mean(0)
    std = xtr.std(0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    xtr = (xtr - mean) / std
    xte = (xte - mean) / std

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    n = xtr.shape[0]
    for epoch in range(30):
        perm = torch.randperm(n)
        batch_losses = []
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            batch_losses.append(loss.item())
        print(f"epoch={epoch} loss={sum(batch_losses) / len(batch_losses)}")

    with torch.no_grad():
        pred = model(xte).argmax(1)
    print(f"test_acc={(pred == yte).float().mean().item()}")


if __name__ == "__main__":
    main()
