import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 128)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(128, 3)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def train_one(lr, trx, tr_y, vx, vy):
    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(trx, tr_y), batch_size=32, shuffle=True)
    best_acc = -1.0
    best_ep = 0
    best_state = None
    for ep in range(1, 41):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(vx).argmax(1) == vy).float().mean().item()
        if acc > best_acc:
            best_acc = acc
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best_acc, best_ep, model


def main():
    d = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=11
    te = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=11
    p = np.random.default_rng(0).permutation(len(d))
    tr, va = d[p[:480]], d[p[480:]]

    trx = torch.tensor(tr[:, :10])
    tr_y = torch.tensor(tr[:, 10]).long()
    mu = trx.mean(dim=0)
    sd = trx.std(dim=0)
    trx = (trx - mu) / sd

    vx = (torch.tensor(va[:, :10]) - mu) / sd
    vy = torch.tensor(va[:, 10]).long()

    tex = (torch.tensor(te[:, :10]) - mu) / sd
    tey = torch.tensor(te[:, 10]).long()

    acc1, ep1, m1 = train_one(0.03, trx, tr_y, vx, vy)
    acc2, ep2, m2 = train_one(0.003, trx, tr_y, vx, vy)

    best_lr = 0.03
    best_ep = ep1
    best_model = m1
    if acc2 > acc1:
        best_lr = 0.003
        best_ep = ep2
        best_model = m2

    best_model.eval()
    with torch.no_grad():
        test_acc = (best_model(tex).argmax(1) == tey).float().mean().item()

    print(f"lr={best_lr}")
    print(f"epochs={best_ep}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
