import copy
import csv

import torch
import torch.nn as nn


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    data = [[float(v) for v in r] for r in rows[1:]]
    x = torch.tensor([r[:-1] for r in data], dtype=torch.float32)
    y = torch.tensor([int(r[-1]) for r in data], dtype=torch.long)
    return x, y


def accuracy(model, x, y):
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
        return (pred == y).float().mean().item()


def main():
    names = ["train.csv", "val.csv", "test.csv"]
    sets = {}
    for name in names:
        try:
            sets[name] = load(name)
        except (OSError, ValueError, IndexError):
            print(f"error: cannot read {name}")
            return

    torch.manual_seed(0)
    x_train, y_train = sets["train.csv"]
    x_val, y_val = sets["val.csv"]
    x_test, y_test = sets["test.csv"]

    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0, unbiased=False).clamp_min(1e-12)
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    model = nn.Sequential(
        nn.Linear(6, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(),
        nn.Linear(32, 4),
    )
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.005)

    n = x_train.shape[0]
    batch = 50
    best_val = -1.0
    best_epoch = -1
    best_state = None
    bad = 0
    for epoch in range(40):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        val_acc = accuracy(model, x_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= 3:
                break

    model.load_state_dict(best_state)
    model.eval()
    test_acc = accuracy(model, x_test, y_test)
    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val:.4f}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
