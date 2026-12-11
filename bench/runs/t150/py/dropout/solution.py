import copy
import csv

import torch
import torch.nn as nn


def load(name):
    with open(name, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [[float(v) for v in row] for row in reader if row]
    return torch.tensor(rows, dtype=torch.float32)


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    tr = load("train.csv")
    va = load("val.csv")
    te = load("test.csv")
    mean = tr[:, :20].mean(dim=0)
    std = tr[:, :20].std(dim=0)
    Xtr = (tr[:, :20] - mean) / std
    ytr = tr[:, 20].long()
    Xva = (va[:, :20] - mean) / std
    yva = va[:, 20].long()
    Xte = (te[:, :20] - mean) / std
    yte = te[:, 20].long()

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(20, 64), nn.ReLU(), nn.Dropout(p=0.5), nn.Linear(64, 4)
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    n = Xtr.shape[0]
    best_val = -1.0
    best_epoch = -1
    best_state = None
    for epoch in range(60):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 20):
            idx = perm[i:i + 20]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        val_acc = accuracy(model, Xva, yva)
        print(f"epoch={epoch} val_acc={val_acc}")
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={accuracy(model, Xte, yte)}")


if __name__ == "__main__":
    main()
