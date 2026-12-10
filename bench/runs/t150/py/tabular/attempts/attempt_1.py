import csv

import torch
import torch.nn as nn


def load(name):
    with open(name, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [[float(v) for v in row] for row in reader if row]
    return torch.tensor(rows, dtype=torch.float32)


def main():
    tr = load("train.csv")
    te = load("test.csv")
    mean = tr[:, :8].mean(dim=0)
    std = tr[:, :8].std(dim=0)
    Xtr = (tr[:, :8] - mean) / std
    ytr = tr[:, 8].long()
    Xte = (te[:, :8] - mean) / std
    yte = te[:, 8].long()

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    n = Xtr.shape[0]
    for epoch in range(30):
        perm = torch.randperm(n)
        batch_losses = []
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            batch_losses.append(loss.item())
        print(f"epoch={epoch} loss={sum(batch_losses) / len(batch_losses)}")

    model.eval()
    with torch.no_grad():
        pred = model(Xte).argmax(dim=1)
    print(f"test_acc={(pred == yte).float().mean().item()}")


if __name__ == "__main__":
    main()
