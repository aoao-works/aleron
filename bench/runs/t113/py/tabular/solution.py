import csv

import torch
import torch.nn as nn


def load(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for r in reader:
            if r:
                rows.append([float(v) for v in r])
    t = torch.tensor(rows, dtype=torch.float32)
    return t[:, :8], t[:, 8].long()


def main():
    torch.manual_seed(0)
    Xtr, ytr = load("train.csv")
    Xte, yte = load("test.csv")

    mu = Xtr.mean(dim=0)
    sd = Xtr.std(dim=0)
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    n = Xtr.shape[0]
    for e in range(30):
        perm = torch.randperm(n)
        batch_losses = []
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            batch_losses.append(loss.item())
        print(f"epoch={e} loss={sum(batch_losses) / len(batch_losses)}")

    with torch.no_grad():
        pred = model(Xte).argmax(dim=1)
        acc = (pred == yte).float().mean().item()
    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
