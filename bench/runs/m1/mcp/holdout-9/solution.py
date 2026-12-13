import copy

import numpy as np
import torch
import torch.nn as nn

SEED = 0
MAX_EPOCHS = 50
PATIENCE = 5
BATCH = 32
VAL_FRAC = 0.2


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    x = data[:, :8]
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

    x_all, y_all = load("train.csv")
    x_test, y_test = load("test.csv")

    # No validation file is given: hold out a fixed 20% of train.csv for
    # early stopping so the test set is never used for model selection.
    perm = rng.permutation(len(x_all))
    n_val = int(round(VAL_FRAC * len(x_all)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    x_tr, y_tr = x_all[tr_idx], y_all[tr_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]

    # Standardize using training-split statistics only.
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0)
    sd[sd == 0] = 1.0

    def prep(x):
        return torch.tensor((x - mu) / sd, dtype=torch.float32)

    X_tr, Y_tr = prep(x_tr), torch.tensor(y_tr)
    X_val, Y_val = prep(x_val), torch.tensor(y_val)
    X_test, Y_test = prep(x_test), torch.tensor(y_test)

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    best_acc = -1.0
    best_epoch = -1
    best_state = None
    bad_epochs = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(len(X_tr))
        for i in range(0, len(X_tr), BATCH):
            idx = order[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(X_tr[idx]), Y_tr[idx])
            loss.backward()
            opt.step()

        val_acc = accuracy(model, X_val, Y_val)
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
    test_acc = accuracy(model, X_test, Y_test)
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
