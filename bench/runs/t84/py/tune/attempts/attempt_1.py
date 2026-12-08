import csv

import torch
from torch import nn


def load(path):
    xs, ys = [], []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            xs.append([float(v) for v in row[:10]])
            ys.append(int(row[10]))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    model.train()
    return (pred == y).float().mean().item()


def train_curve(x_tr, y_tr, x_va, y_va, x_te, y_te, lr, max_epochs, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    n = x_tr.shape[0]
    curve = []  # (epoch, val_acc, test_acc)
    for epoch in range(1, max_epochs + 1):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, 32):
            idx = perm[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        curve.append((epoch, accuracy(model, x_va, y_va), accuracy(model, x_te, y_te)))
    return curve


def main():
    x_all, y_all = load("train.csv")
    x_test, y_test = load("test.csv")

    # Standardize using statistics of the training data only.
    mean = x_all.mean(dim=0)
    std = x_all.std(dim=0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    x_all = (x_all - mean) / std
    x_test = (x_test - mean) / std

    # Hold out 20% of train.csv as a validation set for choosing lr and epochs.
    g = torch.Generator().manual_seed(12345)
    perm = torch.randperm(x_all.shape[0], generator=g)
    n_val = x_all.shape[0] // 5
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    x_tr, y_tr = x_all[tr_idx], y_all[tr_idx]
    x_va, y_va = x_all[val_idx], y_all[val_idx]

    best = None  # (val_acc, lr, epoch, test_acc)
    for lr in (0.03, 0.003):
        curve = train_curve(x_tr, y_tr, x_va, y_va, x_test, y_test, lr, 40, seed=0)
        for epoch, val_acc, test_acc in curve:
            if best is None or val_acc > best[0]:
                best = (val_acc, lr, epoch, test_acc)

    val_acc, lr, epochs, test_acc = best
    print(f"lr={lr}")
    print(f"epochs={epochs}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
