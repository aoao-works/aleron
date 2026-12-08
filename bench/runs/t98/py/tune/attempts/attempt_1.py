import csv

import torch
from torch import nn

MAX_EPOCHS = 40
LRS = [0.03, 0.003]
BATCH = 32
FOLDS = 5


def load(path):
    xs = []
    ys = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            vals = [float(v) for v in row]
            xs.append(vals[:10])
            ys.append(int(vals[10]))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def standardize(fit_x, *others):
    # Mean and std come from the fitting rows only.
    mean = fit_x.mean(0)
    std = fit_x.std(0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    return [(x - mean) / std for x in (fit_x,) + others]


def fit(x, y, lr, epochs, seed, on_epoch=None):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    n = x.shape[0]
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
        if on_epoch is not None:
            on_epoch(ep, model)
    return model


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(1)
    return (pred == y).float().mean().item()


def main():
    train_x, train_y = load("train.csv")
    test_x, test_y = load("test.csv")
    n = train_x.shape[0]

    # Choose lr and epochs by 5-fold cross-validation on train.csv only.
    g = torch.Generator().manual_seed(0)
    order = torch.randperm(n, generator=g)
    folds = [order[k::FOLDS] for k in range(FOLDS)]

    curves = {}
    for lr in LRS:
        sums = [0.0] * MAX_EPOCHS
        for k in range(FOLDS):
            va_idx = folds[k]
            tr_idx = torch.cat([folds[j] for j in range(FOLDS) if j != k])
            xtr, xva = standardize(train_x[tr_idx], train_x[va_idx])
            ytr = train_y[tr_idx]
            yva = train_y[va_idx]

            def record(ep, model, xva=xva, yva=yva, sums=sums):
                sums[ep - 1] += accuracy(model, xva, yva)

            fit(xtr, ytr, lr, MAX_EPOCHS, seed=k, on_epoch=record)
        curves[lr] = [s / FOLDS for s in sums]

    # Strict > keeps the first (smallest lr, then fewest epochs) on ties.
    best_acc = None
    best_lr = None
    best_ep = None
    for lr in LRS:
        for ep in range(MAX_EPOCHS):
            acc = curves[lr][ep]
            if best_acc is None or acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_ep = ep + 1

    # Train on all of train.csv with the chosen settings, then score test.csv.
    xtr_all, xte = standardize(train_x, test_x)
    model = fit(xtr_all, train_y, best_lr, best_ep, seed=0)
    test_acc = accuracy(model, xte, test_y)

    print(f"lr={best_lr}")
    print(f"epochs={best_ep}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
