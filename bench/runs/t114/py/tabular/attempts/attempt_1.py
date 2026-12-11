import csv

import torch
import torch.nn as nn


def read(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f)][1:]
    rows = [r for r in rows if r]
    x = torch.tensor([[float(v) for v in r[:8]] for r in rows], dtype=torch.float32)
    y = torch.tensor([int(float(r[8])) for r in rows], dtype=torch.long)
    return x, y


def main():
    torch.manual_seed(0)
    xtr, ytr = read("train.csv")
    xte, yte = read("test.csv")

    mean = xtr.mean(dim=0)
    std = xtr.std(dim=0)
    xtr = (xtr - mean) / std
    xte = (xte - mean) / std

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    n = xtr.shape[0]
    for epoch in range(30):
        perm = torch.randperm(n)
        batch_losses = []
        for start in range(0, n, 32):
            idx = perm[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            batch_losses.append(loss.item())
        print(f"epoch={epoch} loss={sum(batch_losses) / len(batch_losses):.6f}")

    with torch.no_grad():
        pred = model(xte).argmax(dim=1)
        acc = (pred == yte).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
