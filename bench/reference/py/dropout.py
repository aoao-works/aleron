import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(name):
    d = np.loadtxt(name, delimiter=",", skiprows=1, ndmin=2)
    return torch.tensor(d[:, :20], dtype=torch.float32), torch.tensor(d[:, 20], dtype=torch.long)


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(dim=1) == y).float().mean().item()


def main():
    xtr, ytr = load("train.csv")
    xva, yva = load("val.csv")
    xte, yte = load("test.csv")
    mu, sd = xtr.mean(dim=0), xtr.std(dim=0)
    xtr, xva, xte = (xtr - mu) / sd, (xva - mu) / sd, (xte - mu) / sd
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, 4))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    best_acc, best_epoch, best_state = -1.0, 0, copy.deepcopy(model.state_dict())
    n = xtr.shape[0]
    for epoch in range(60):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 20):
            idx = perm[i:i + 20]
            opt.zero_grad()
            F.cross_entropy(model(xtr[idx]), ytr[idx]).backward()
            opt.step()
        val_acc = accuracy(model, xva, yva)
        print(f"epoch={epoch} val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={accuracy(model, xte, yte):.4f}")


if __name__ == "__main__":
    main()
