import copy
import numpy as np
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))

    def forward(self, x):
        return self.net(x)


def main():
    d = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=11
    t = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=11
    x = torch.tensor(d[:, :10])
    y = torch.tensor(d[:, 10]).long()
    xt = torch.tensor(t[:, :10])
    yt = torch.tensor(t[:, 10]).long()

    # shuffle the training rows once, then split 480 for training and 120 for validation
    perm0 = torch.randperm(600)
    x = x[perm0]
    y = y[perm0]
    xtr = x[:480]
    ytr = y[:480]
    xv = x[480:]
    yv = y[480:]

    # standardize with statistics of the training split only
    mu = xtr.mean(dim=0)
    sd = xtr.std(dim=0)
    xtr = (xtr - mu) / sd
    xv = (xv - mu) / sd
    xt = (xt - mu) / sd

    loss_fn = nn.CrossEntropyLoss()
    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    best_val = -1.0
    best_lr = 0.03
    best_ep = 0
    best_state = None
    for lr in [0.03, 0.003]:
        model = Net()
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for ep in range(1, 41):
            perm = torch.randperm(480)
            for i in range(0, 480, 32):
                idx = perm[i:i + 32]
                xb = xtr[idx]
                yb = ytr[idx]
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
            va = (model(xv).argmax(1) == yv).float().mean().item()
            if va > best_val:
                best_val = va
                best_lr = lr
                best_ep = ep
                best_state = copy.deepcopy(model.state_dict())

    # restore the weights of the selected (learning rate, epoch) and evaluate on test
    model.load_state_dict(best_state)
    acc = (model(xt).argmax(1) == yt).float().mean().item()
    print(f"lr={best_lr}")
    print(f"epochs={best_ep}")
    print(f"test_acc={acc}")


main()
