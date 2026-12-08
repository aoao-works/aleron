import csv

import torch
from torch import nn


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    data = rows[1:]
    xs = [[float(v) for v in r[:10]] for r in data]
    ys = [int(float(r[10])) for r in data]
    return xs, ys


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    model.train()
    return (pred == y).float().mean().item()


def train_epochs(x, y, lr, epochs, seed, x_eval=None, y_eval=None):
    # Trains one model; returns accuracy on the evaluation set after each epoch.
    torch.manual_seed(seed)
    model = make_model()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = x.shape[0]
    history = []
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
        if x_eval is not None:
            history.append(accuracy(model, x_eval, y_eval))
    return model, history


def main():
    train_x, train_y = read_csv("train.csv")
    test_x, test_y = read_csv("test.csv")

    # Standardize with statistics from the training rows only.
    n_train = len(train_x)
    means = [sum(r[j] for r in train_x) / n_train for j in range(10)]
    stds = []
    for j in range(10):
        var = sum((r[j] - means[j]) ** 2 for r in train_x) / n_train
        s = var ** 0.5
        stds.append(s if s > 0 else 1.0)

    def standardize(rows):
        return torch.tensor(
            [[(r[j] - means[j]) / stds[j] for j in range(10)] for r in rows],
            dtype=torch.float32,
        )

    x_all = standardize(train_x)
    y_all = torch.tensor(train_y, dtype=torch.long)
    x_test = standardize(test_x)
    y_test = torch.tensor(test_y, dtype=torch.long)

    # Choose lr and epochs on a validation split carved out of the training rows.
    g = torch.Generator().manual_seed(12345)
    order = torch.randperm(n_train, generator=g)
    n_val = n_train // 5
    val_idx = order[:n_val]
    fit_idx = order[n_val:]
    x_fit, y_fit = x_all[fit_idx], y_all[fit_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]

    best_acc = -1.0
    best_lr = None
    best_epochs = None
    for lr in [0.03, 0.003]:
        _, history = train_epochs(x_fit, y_fit, lr, 40, seed=1, x_eval=x_val, y_eval=y_val)
        for e, acc in enumerate(history, start=1):
            if acc > best_acc + 1e-9:
                best_acc = acc
                best_lr = lr
                best_epochs = e

    # Train the model with the chosen settings on all training rows and test it.
    model, _ = train_epochs(x_all, y_all, best_lr, best_epochs, seed=1)
    test_acc = accuracy(model, x_test, y_test)

    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
