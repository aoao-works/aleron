import numpy as np
import torch
from torch import nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    x = data[:, :10].astype(np.float32)
    y = data[:, 10].astype(np.int64)
    return x, y


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(x)).argmax(dim=1)
    return (pred == torch.tensor(y)).float().mean().item()


def train_epochs(x, y, lr, max_epochs):
    """Train from a fixed seed; yield (epoch, model) after each epoch, epoch counted from 1."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    xt = torch.tensor(x)
    yt = torch.tensor(y)
    gen = torch.Generator()
    gen.manual_seed(0)
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt), 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        yield epoch, model


def main():
    train_x, train_y = load("train.csv")
    test_x, test_y = load("test.csv")

    # Standardize with statistics of the training features (labels are not used).
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std == 0] = 1.0
    train_x = ((train_x - mean) / std).astype(np.float32)
    test_x = ((test_x - mean) / std).astype(np.float32)

    # Choose lr and epochs on a validation split carved out of the training data,
    # so the test set is not used for selection.
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(train_x))
    n_val = len(train_x) // 5
    val_idx = perm[:n_val]
    fit_idx = perm[n_val:]
    fit_x, fit_y = train_x[fit_idx], train_y[fit_idx]
    val_x, val_y = train_x[val_idx], train_y[val_idx]

    best_acc = -1.0
    best_lr = None
    best_epochs = None
    for lr in (0.03, 0.003):
        for epoch, model in train_epochs(fit_x, fit_y, lr, 40):
            acc = accuracy(model, val_x, val_y)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_epochs = epoch

    # Retrain on all training rows with the chosen settings and evaluate on test.
    final_model = None
    for epoch, model in train_epochs(train_x, train_y, best_lr, best_epochs):
        final_model = model
    test_acc = accuracy(final_model, test_x, test_y)

    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
