import copy
import csv
import os

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0
HOLDOUT_FRAC = 0.2
BATCH_SIZE = 32
MAX_EPOCHS = 50
PATIENCE = 5


def load_csv(path):
    xs, ys = [], []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            xs.append([float(v) for v in row[:8]])
            ys.append(int(float(row[8])))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)

    x_all, y_all = load_csv(os.path.join(HERE, "train.csv"))
    x_test, y_test = load_csv(os.path.join(HERE, "test.csv"))

    # No validation file is given: hold out a fixed random 20% of train.csv
    # for early stopping. The model is trained on the remaining 80%.
    n = x_all.shape[0]
    perm = torch.randperm(n, generator=gen)
    n_val = int(round(n * HOLDOUT_FRAC))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    x_tr, y_tr = x_all[tr_idx], y_all[tr_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]

    # Standardize using statistics of the training portion only.
    mean = x_tr.mean(dim=0)
    std = x_tr.std(dim=0, unbiased=False)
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
    wait = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(x_tr.shape[0], generator=gen)
        for start in range(0, x_tr.shape[0], BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(x_tr[batch]), y_tr[batch])
            loss.backward()
            opt.step()

        val_acc = accuracy(model, x_val, y_val)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, x_test, y_test)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
