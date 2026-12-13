import copy

import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    x = data[:, :8]
    y = data[:, 8].astype(np.int64)
    return x, y


def main():
    torch.manual_seed(0)
    np.random.seed(0)

    x_train, y_train = load("train.csv")
    x_test, y_test = load("test.csv")

    # Standardize with training statistics only.
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1.0
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    # No validation file is given: hold out 20% of train.csv as validation
    # for early stopping. test.csv is never used for training or selection.
    p = np.random.default_rng(0).permutation(len(x_train))
    k = int(round(0.8 * len(x_train)))
    x_val, y_val = x_train[p[k:]], y_train[p[k:]]
    x_train, y_train = x_train[p[:k]], y_train[p[:k]]

    xtr = torch.tensor(x_train, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.long)
    xva = torch.tensor(x_val, dtype=torch.float32)
    yva = torch.tensor(y_val, dtype=torch.long)
    xte = torch.tensor(x_test, dtype=torch.float32)
    yte = torch.tensor(y_test, dtype=torch.long)

    model = nn.Sequential(
        nn.Linear(8, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    def accuracy(x, y):
        model.eval()
        with torch.no_grad():
            pred = model(x).argmax(dim=1)
            return (pred == y).float().mean().item()

    max_epochs = 50
    patience = 5
    best_acc = -1.0
    best_epoch = -1
    best_state = None
    epochs_since_improvement = 0

    n = xtr.shape[0]
    batch_size = 32

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()

        monitored = accuracy(xva, yva)
        if monitored > best_acc:
            best_acc = monitored
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1
            if epochs_since_improvement >= patience:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(xte, yte)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
