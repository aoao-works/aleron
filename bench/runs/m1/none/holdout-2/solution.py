import csv
import copy
import os

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0


def load_csv(path):
    feats, labels = [], []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            feats.append([float(v) for v in row[:8]])
            labels.append(int(float(row[8])))
    return torch.tensor(feats, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(SEED)

    x_all, y_all = load_csv(os.path.join(HERE, "train.csv"))
    x_test, y_test = load_csv(os.path.join(HERE, "test.csv"))

    # No validation file is given: hold out 20% of train.csv (fixed seed) as the
    # validation set used for early stopping.
    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(x_all.shape[0], generator=gen)
    n_val = int(round(0.2 * x_all.shape[0]))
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

    model = nn.Sequential(
        nn.Linear(8, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    max_epochs = 50
    patience = 5
    best_acc = -1.0
    best_epoch = -1
    best_state = None
    bad_epochs = 0

    n_tr = x_tr.shape[0]
    batch_size = 32

    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(n_tr, generator=gen)
        for start in range(0, n_tr, batch_size):
            idx = order[start:start + batch_size]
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
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, x_test, y_test)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
