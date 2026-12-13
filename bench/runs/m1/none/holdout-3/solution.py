import copy

import numpy as np
import torch
from torch import nn


def load(path):
    data = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=np.float64)
    x = data[:, :8]
    y = data[:, 8].astype(np.int64)
    return x, y


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
        return (pred == y).float().mean().item()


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

    xt = torch.tensor(x_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.long)
    xs = torch.tensor(x_test, dtype=torch.float32)
    ys = torch.tensor(y_test, dtype=torch.long)

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # No validation file is given, so the monitored accuracy is the
    # training-set accuracy (evaluated after each epoch).
    best_acc = -1.0
    best_epoch = -1
    best_state = None
    epochs_no_improve = 0
    n = xt.shape[0]
    batch_size = 32

    for epoch in range(50):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(xt[idx]), yt[idx])
            loss.backward()
            optimizer.step()

        acc = accuracy(model, xt, yt)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= 5:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, xs, ys)
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
