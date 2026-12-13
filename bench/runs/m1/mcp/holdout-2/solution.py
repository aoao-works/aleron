import copy
import csv

import torch
import torch.nn as nn

SEED = 0
VAL_FRACTION = 0.2
MAX_EPOCHS = 50
PATIENCE = 5
BATCH_SIZE = 32


def load(path):
    xs, ys = [], []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            xs.append([float(v) for v in row[:8]])
            ys.append(int(row[8]))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(SEED)

    x_all, y_all = load("train.csv")
    x_test, y_test = load("test.csv")

    # No validation file is given: hold out a fixed, seeded 20% of train.csv
    # for early stopping. The test set is never used for training or selection.
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(x_all.shape[0], generator=g)
    n_val = int(round(VAL_FRACTION * x_all.shape[0]))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    x_tr, y_tr = x_all[tr_idx], y_all[tr_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]

    # Standardize using training-split statistics only.
    mean = x_tr.mean(dim=0)
    std = x_tr.std(dim=0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    x_tr = (x_tr - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    best_acc = -1.0
    best_epoch = -1
    best_state = None
    epochs_since_best = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(x_tr.shape[0])
        for start in range(0, x_tr.shape[0], BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()

        val_acc = accuracy(model, x_val, y_val)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_since_best = 0
        else:
            epochs_since_best += 1
            if epochs_since_best >= PATIENCE:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, x_test, y_test)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
