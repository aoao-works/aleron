import numpy as np
import torch
from torch import nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, :10].astype(np.float32), data[:, 10].astype(np.int64)


def standardize_stats(x):
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(x)).argmax(dim=1).numpy()
    return float((pred == y).mean())


def train(x, y, lr, epochs, eval_fn=None):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xt = torch.from_numpy(x)
    yt = torch.from_numpy(y)
    n = len(xt)
    scores = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        if eval_fn is not None:
            scores.append(eval_fn(model))
    return model, scores


def main():
    x_tr, y_tr = load("train.csv")
    x_te, y_te = load("test.csv")

    # Choose lr and epochs on a validation split carved out of train.csv
    # (standardization statistics come from the training part only).
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(x_tr))
    va_idx = perm[:120]
    fit_idx = perm[120:]
    mean, std = standardize_stats(x_tr[fit_idx])
    x_fit = (x_tr[fit_idx] - mean) / std
    x_va = (x_tr[va_idx] - mean) / std
    y_fit = y_tr[fit_idx]
    y_va = y_tr[va_idx]

    best = None  # (val_acc, lr, epochs)
    for lr in (0.03, 0.003):
        _, scores = train(x_fit, y_fit, lr, 40,
                          eval_fn=lambda m: accuracy(m, x_va, y_va))
        for ep, acc in enumerate(scores, start=1):
            # strict '>' keeps the earliest (fewest epochs, first lr) on ties
            if best is None or acc > best[0]:
                best = (acc, lr, ep)

    _, chosen_lr, chosen_epochs = best

    # Retrain on all of train.csv with the chosen settings and score on test.csv.
    mean, std = standardize_stats(x_tr)
    x_all = (x_tr - mean) / std
    x_test = (x_te - mean) / std
    model, _ = train(x_all, y_tr, chosen_lr, chosen_epochs)
    test_acc = accuracy(model, x_test, y_te)

    print(f"lr={chosen_lr}")
    print(f"epochs={chosen_epochs}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
