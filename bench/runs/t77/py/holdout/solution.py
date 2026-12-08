import copy
import csv

import torch
from torch import nn

SEED = 0
BATCH_SIZE = 32
MAX_EPOCHS = 50
PATIENCE = 5


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    x = [[float(v) for v in r[:-1]] for r in rows]
    y = [int(float(r[-1])) for r in rows]
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)

    x_all, y_all = load("train.csv")
    x_test, y_test = load("test.csv")

    # Shuffle training rows and split off a validation part (never trained on).
    n = len(x_all)
    perm = torch.randperm(n, generator=gen)
    n_val = n // 5
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    x_tr, y_tr = x_all[tr_idx], y_all[tr_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]

    # Standardize using the training part only.
    mean = x_tr.mean(dim=0)
    std = x_tr.std(dim=0).clamp_min(1e-8)
    x_tr = (x_tr - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    best_acc = -1.0
    best_epoch = -1
    best_state = None
    bad_epochs = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(len(x_tr), generator=gen)
        for i in range(0, len(x_tr), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            optimizer.zero_grad()
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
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
    test_acc = accuracy(model, x_test, y_test)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
