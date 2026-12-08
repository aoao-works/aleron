import copy

import numpy as np
import torch
from torch import nn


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

    # Standardize using training statistics only.
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1.0
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    xtr = torch.tensor(x_train, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.long)
    xte = torch.tensor(x_test, dtype=torch.float32)
    yte = torch.tensor(y_test, dtype=torch.long)

    model = nn.Sequential(
        nn.Linear(8, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    n = xtr.shape[0]
    batch_size = 32
    max_epochs = 50
    patience = 5

    best_acc = -1.0
    best_epoch = -1
    best_state = None
    epochs_no_improve = 0

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()

        # Monitored accuracy: training-set accuracy (no validation file given).
        model.eval()
        with torch.no_grad():
            preds = model(xtr).argmax(dim=1)
            acc = (preds == ytr).float().mean().item()

        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_preds = model(xte).argmax(dim=1)
        test_acc = (test_preds == yte).float().mean().item()

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
