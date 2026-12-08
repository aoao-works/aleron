import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def load(name):
    d = np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float32)  # cols=9
    x = torch.tensor(d[:, :8])
    y = torch.tensor(d[:, 8]).long()
    return x, y


def main():
    x_all, y_all = load("train.csv")
    x_test, y_test = load("test.csv")

    perm = torch.randperm(x_all.shape[0])
    x_tr = x_all[perm[:640]]
    y_tr = y_all[perm[:640]]
    x_va = x_all[perm[640:]]
    y_va = y_all[perm[640:]]

    mean = x_tr.mean(dim=0)
    std = x_tr.std(dim=0)
    x_tr = (x_tr - mean) / std
    x_va = (x_va - mean) / std
    x_test = (x_test - mean) / std

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=32, shuffle=True)

    best = -1.0
    best_epoch = -1
    best_state = None
    bad = 0
    for epoch in range(50):
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        acc = (model(x_va).argmax(1) == y_va).float().mean().item()
        if acc > best:
            best = acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
        if bad >= 5:
            break

    model.load_state_dict(best_state)
    test_acc = (model(x_test).argmax(1) == y_test).float().mean().item()
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc:.4f}")


main()
