import csv

import torch
import torch.nn as nn


FILES = ("train.csv", "val.csv", "test.csv")


def read_matrix(name):
    """Return (features, labels) as Python lists, or None if the file cannot be read."""
    feats = []
    labels = []
    try:
        with open(name, newline="") as f:
            reader = csv.reader(f)
            next(reader)  # header line
            for row in reader:
                if not row:
                    continue
                vals = [float(v) for v in row]
                if len(vals) < 7:
                    raise ValueError("short row")
                feats.append(vals[:6])
                labels.append(int(vals[6]))
    except (OSError, ValueError, StopIteration):
        return None
    return feats, labels


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(dim=1) == y).float().mean().item()


def main():
    loaded = {}
    for name in FILES:
        result = read_matrix(name)
        if result is None:
            print(f"error: cannot read {name}")
            return
        loaded[name] = result

    X_tr = torch.tensor(loaded["train.csv"][0], dtype=torch.float32)
    y_tr = torch.tensor(loaded["train.csv"][1], dtype=torch.long)
    X_va = torch.tensor(loaded["val.csv"][0], dtype=torch.float32)
    y_va = torch.tensor(loaded["val.csv"][1], dtype=torch.long)
    X_te = torch.tensor(loaded["test.csv"][0], dtype=torch.float32)
    y_te = torch.tensor(loaded["test.csv"][1], dtype=torch.long)

    # Standardize with training-set statistics.
    mean = X_tr.mean(dim=0)
    std = X_tr.std(dim=0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    X_tr = (X_tr - mean) / std
    X_va = (X_va - mean) / std
    X_te = (X_te - mean) / std

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(6, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 4),
    )
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.005)

    n = X_tr.shape[0]
    batch = 50
    best_val = -1.0
    best_epoch = -1
    best_state = None
    bad_epochs = 0

    for epoch in range(40):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            opt.zero_grad()
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()

        val_acc = accuracy(model, X_va, y_va)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= 3:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, X_te, y_te)

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
