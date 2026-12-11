import copy
import csv

import torch
import torch.nn as nn


def load(path):
    try:
        rows = []
        with open(path, newline="") as f:
            reader = csv.reader(f)
            next(reader)
            for r in reader:
                if r:
                    rows.append([float(v) for v in r])
        t = torch.tensor(rows, dtype=torch.float32)
        return t[:, :6], t[:, 6].long()
    except (OSError, ValueError, StopIteration, IndexError):
        return None


def accuracy(model, X, y):
    with torch.no_grad():
        return (model(X).argmax(dim=1) == y).float().mean().item()


def main():
    names = ["train.csv", "val.csv", "test.csv"]
    data = {}
    for name in names:
        result = load(name)
        if result is None:
            print(f"error: cannot read {name}")
            return
        data[name] = result

    Xtr, ytr = data["train.csv"]
    Xva, yva = data["val.csv"]
    Xte, yte = data["test.csv"]

    torch.manual_seed(0)

    mu = Xtr.mean(dim=0)
    sd = Xtr.std(dim=0)
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd
    Xte = (Xte - mu) / sd

    model = nn.Sequential(
        nn.Linear(6, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(),
        nn.Linear(32, 4),
    )
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.005)

    n = Xtr.shape[0]
    best_val = -1.0
    best_epoch = -1
    best_state = None
    bad = 0
    for e in range(40):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 50):
            idx = perm[i:i + 50]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

        model.eval()
        val_acc = accuracy(model, Xva, yva)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = e
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= 3:
                break

    model.load_state_dict(best_state)
    model.eval()
    test_acc = accuracy(model, Xte, yte)
    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
