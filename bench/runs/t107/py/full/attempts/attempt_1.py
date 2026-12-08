import csv
import copy

import torch
import torch.nn as nn

FILES = ["train.csv", "val.csv", "test.csv"]


def read_rows(name):
    rows_x = []
    rows_y = []
    with open(name, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for r in reader:
            if not any(c.strip() for c in r):
                continue
            rows_x.append([float(v) for v in r[:6]])
            rows_y.append(int(float(r[6])))
    return rows_x, rows_y


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
        return (pred == y).float().mean().item()


def main():
    data = {}
    for name in FILES:
        try:
            data[name] = read_rows(name)
        except (OSError, ValueError, IndexError, StopIteration, UnicodeDecodeError):
            print(f"error: cannot read {name}")
            return

    torch.manual_seed(0)

    Xtr_raw, ytr_list = data["train.csv"]
    Xva_raw, yva_list = data["val.csv"]
    Xte_raw, yte_list = data["test.csv"]

    Xtr_t = torch.tensor(Xtr_raw, dtype=torch.float32)
    mean = Xtr_t.mean(dim=0)
    std = Xtr_t.std(dim=0)
    std[std == 0] = 1.0

    def standardize(rows):
        return (torch.tensor(rows, dtype=torch.float32) - mean) / std

    Xtr = standardize(Xtr_raw)
    Xva = standardize(Xva_raw)
    Xte = standardize(Xte_raw)
    ytr = torch.tensor(ytr_list, dtype=torch.long)
    yva = torch.tensor(yva_list, dtype=torch.long)
    yte = torch.tensor(yte_list, dtype=torch.long)

    model = nn.Sequential(
        nn.Linear(6, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 4),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    n = Xtr.shape[0]
    batch_size = 50
    best_val = -1.0
    best_epoch = 0
    best_state = None
    bad_epochs = 0

    for epoch in range(40):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        val_acc = accuracy(model, Xva, yva)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= 3:
                break

    model.load_state_dict(best_state)
    model.eval()
    test_acc = accuracy(model, Xte, yte)

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
