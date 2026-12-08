import csv
import copy

import torch
import torch.nn as nn


def load(path):
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))[1:]
    x = torch.tensor([[float(v) for v in r[:8]] for r in rows], dtype=torch.float32)
    y = torch.tensor([int(float(r[8])) for r in rows], dtype=torch.long)
    return x, y


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)

    x_train_all, y_train_all = load("train.csv")
    x_test, y_test = load("test.csv")

    # No validation file is given: hold out a fixed 20% of train.csv for early stopping.
    perm = torch.randperm(x_train_all.shape[0], generator=gen)
    n_val = x_train_all.shape[0] // 5
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    x_tr, y_tr = x_train_all[tr_idx], y_train_all[tr_idx]
    x_val, y_val = x_train_all[val_idx], y_train_all[val_idx]

    # Standardize using statistics of the training portion only.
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
    bad_epochs = 0
    n = x_tr.shape[0]
    batch = 32

    for epoch in range(50):
        model.train()
        order = torch.randperm(n, generator=gen)
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            opt.zero_grad()
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()

        val_acc = accuracy(model, x_val, y_val)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= 5:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, x_test, y_test)
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
