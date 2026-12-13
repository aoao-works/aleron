import copy
import csv
import os

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0
HOLDOUT_FRACTION = 0.2
MAX_EPOCHS = 50
PATIENCE = 5
BATCH_SIZE = 32


def load_csv(path):
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        rows = [r for r in reader if r]
    x = torch.tensor([[float(v) for v in r[:8]] for r in rows], dtype=torch.float32)
    y = torch.tensor([int(float(r[8])) for r in rows], dtype=torch.long)
    return x, y


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(SEED)

    x_train_all, y_train_all = load_csv(os.path.join(HERE, "train.csv"))
    x_test, y_test = load_csv(os.path.join(HERE, "test.csv"))

    # No validation file is given: hold out a fixed random fraction of train.csv
    # for early stopping monitoring.
    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(x_train_all.shape[0], generator=gen)
    n_val = int(round(HOLDOUT_FRACTION * x_train_all.shape[0]))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    x_tr, y_tr = x_train_all[tr_idx], y_train_all[tr_idx]
    x_val, y_val = x_train_all[val_idx], y_train_all[val_idx]

    # Standardize using statistics of the training portion only.
    mean = x_tr.mean(dim=0)
    std = x_tr.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))
    x_tr = (x_tr - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    best_acc = -1.0
    best_epoch = -1
    best_state = None
    epochs_without_improvement = 0

    n_tr = x_tr.shape[0]
    for epoch in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(n_tr, generator=gen)
        for start in range(0, n_tr, BATCH_SIZE):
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
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, x_test, y_test)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
