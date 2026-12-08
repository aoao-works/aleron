import copy

import numpy as np
import torch
import torch.nn as nn


def load(name):
    try:
        return np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float64)
    except Exception:
        print("error: cannot read " + name)
        return None


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
        return (pred == y).float().mean().item()


def main():
    loaded = []
    for name in ["train.csv", "val.csv", "test.csv"]:
        arr = load(name)
        if arr is None:
            return
        loaded.append(arr)
    train, val, test = loaded

    X_train = train[:, 0:6]
    y_train = train[:, 6].astype(np.int64)
    X_val = val[:, 0:6]
    y_val = val[:, 6].astype(np.int64)
    X_test = test[:, 0:6]
    y_test = test[:, 6].astype(np.int64)

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    Xtr = torch.tensor(X_train, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.long)
    Xva = torch.tensor(X_val, dtype=torch.float32)
    yva = torch.tensor(y_val, dtype=torch.long)
    Xte = torch.tensor(X_test, dtype=torch.float32)
    yte = torch.tensor(y_test, dtype=torch.long)

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(6, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 4),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    n = Xtr.shape[0]
    best_val_acc = -1.0
    best_epoch = -1
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(40):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, 50):
            idx = perm[start:start + 50]
            optimizer.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        val_acc = accuracy(model, Xva, yva)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= 3:
                break

    model.load_state_dict(best_state)
    model.eval()
    test_acc = accuracy(model, Xte, yte)

    print("best_epoch=" + str(best_epoch))
    print("best_val_acc=" + str(best_val_acc))
    print("test_acc=" + str(test_acc))


main()
