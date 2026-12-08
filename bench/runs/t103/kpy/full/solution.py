import copy

import numpy as np
import torch
import torch.nn as nn


def load(name):
    try:
        data = np.loadtxt(name, delimiter=",", skiprows=1)
    except OSError:
        return None
    return data


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    train = load("train.csv")
    if train is None:
        print("error: cannot read train.csv")
        return
    val = load("val.csv")
    if val is None:
        print("error: cannot read val.csv")
        return
    test = load("test.csv")
    if test is None:
        print("error: cannot read test.csv")
        return

    x_train = torch.tensor(train[:, :6], dtype=torch.float32)
    y_train = torch.tensor(train[:, 6].astype(np.int64), dtype=torch.long)
    x_val = torch.tensor(val[:, :6], dtype=torch.float32)
    y_val = torch.tensor(val[:, 6].astype(np.int64), dtype=torch.long)
    x_test = torch.tensor(test[:, :6], dtype=torch.float32)
    y_test = torch.tensor(test[:, 6].astype(np.int64), dtype=torch.long)

    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0)
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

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

    n = x_train.shape[0]
    batch_size = 50
    best_val_acc = -1.0
    best_epoch = -1
    best_state = None
    stale = 0

    for epoch in range(40):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()

        val_acc = accuracy(model, x_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= 3:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, x_test, y_test)

    print("best_epoch=" + str(best_epoch))
    print("best_val_acc=" + str(best_val_acc))
    print("test_acc=" + str(test_acc))


if __name__ == "__main__":
    main()
