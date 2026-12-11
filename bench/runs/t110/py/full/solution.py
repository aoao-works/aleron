import csv

import torch
from torch import nn


FILES = ["train.csv", "val.csv", "test.csv"]


def load(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header line
        for row in reader:
            if not row or all(cell.strip() == "" for cell in row):
                continue
            feats = [float(v) for v in row[:6]]
            label = int(float(row[6]))
            rows.append((feats, label))
    xs = [r[0] for r in rows]
    ys = [r[1] for r in rows]
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
        return (pred == y).float().mean().item()


def main():
    data = {}
    for name in FILES:
        try:
            data[name] = load(name)
        except Exception:
            print(f"error: cannot read {name}")
            return

    torch.manual_seed(0)

    x_train, y_train = data["train.csv"]
    x_val, y_val = data["val.csv"]
    x_test, y_test = data["test.csv"]

    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    model = nn.Sequential(
        nn.Linear(6, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 4),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    batch_size = 50
    max_epochs = 40
    patience = 3

    best_val_acc = -1.0
    best_epoch = -1
    best_state = None
    bad_epochs = 0
    n = x_train.shape[0]

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()

        val_acc = accuracy(model, x_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, x_test, y_test)

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val_acc}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
