import copy

import numpy as np
import torch
from torch import nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    X = data[:, :8]
    y = data[:, 8].astype(np.int64)
    return X, y


def main():
    X_train, y_train = load("train.csv")
    X_test, y_test = load("test.csv")

    # Standardize using training statistics only.
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    Xtr = torch.tensor(X_train, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.long)
    Xte = torch.tensor(X_test, dtype=torch.float32)
    yte = torch.tensor(y_test, dtype=torch.long)

    torch.manual_seed(0)
    gen = torch.Generator()
    gen.manual_seed(0)

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    def accuracy(X, y):
        model.eval()
        with torch.no_grad():
            pred = model(X).argmax(dim=1)
            return (pred == y).float().mean().item()

    # No validation file is given, so the monitored accuracy is the
    # accuracy on the training data, evaluated after each epoch.
    n = Xtr.shape[0]
    batch_size = 32
    max_epochs = 50
    patience = 5

    best_acc = -1.0
    best_epoch = -1
    best_state = None
    bad_epochs = 0

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

        acc = accuracy(Xtr, ytr)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(Xte, yte)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc:.6f}")


if __name__ == "__main__":
    main()
