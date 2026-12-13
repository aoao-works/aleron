import copy

import numpy as np
import torch
import torch.nn as nn

SEED = 0
VAL_FRACTION = 0.2
MAX_EPOCHS = 50
PATIENCE = 5
BATCH_SIZE = 32


def load(path):
    data = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=np.float64)
    x = data[:, :8].astype(np.float32)
    y = data[:, 8].astype(np.int64)
    return x, y


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    x_train_all, y_train_all = load("train.csv")
    x_test, y_test = load("test.csv")

    # No validation file is given: hold out a validation split from train.csv
    # for early stopping. The test set is never used for training or selection.
    perm = rng.permutation(len(x_train_all))
    n_val = int(round(VAL_FRACTION * len(x_train_all)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    x_tr, y_tr = x_train_all[tr_idx], y_train_all[tr_idx]
    x_val, y_val = x_train_all[val_idx], y_train_all[val_idx]

    # Standardize using statistics of the training portion only.
    mean = x_tr.mean(axis=0)
    std = x_tr.std(axis=0)
    std[std == 0] = 1.0
    x_tr = (x_tr - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    x_tr = torch.from_numpy(x_tr)
    y_tr = torch.from_numpy(y_tr)
    x_val = torch.from_numpy(x_val)
    y_val = torch.from_numpy(y_val)
    x_test = torch.from_numpy(x_test)
    y_test = torch.from_numpy(y_test)

    model = nn.Sequential(
        nn.Linear(8, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    best_acc = -1.0
    best_epoch = -1
    best_state = None
    bad_epochs = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(len(x_tr))
        for start in range(0, len(x_tr), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            optimizer.zero_grad()
            loss = criterion(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            optimizer.step()

        val_acc = accuracy(model, x_val, y_val)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break

    model.load_state_dict(best_state)
    print(f"best_epoch={best_epoch}")
    test_acc = accuracy(model, x_test, y_test)
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
