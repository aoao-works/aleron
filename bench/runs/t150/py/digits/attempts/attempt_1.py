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
    Xtr = tr[:, :64].reshape(-1, 1, 8, 8)
    ytr = tr[:, 64].long()
    Xte = te[:, :64].reshape(-1, 1, 8, 8)
    yte = te[:, 64].long()

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 2 * 2, 4),
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    n = Xtr.shape[0]
    for epoch in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(Xte).argmax(dim=1)
    print(f"test_acc={(pred == yte).float().mean().item()}")


if __name__ == "__main__":
    main()
