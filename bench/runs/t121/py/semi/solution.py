import csv
import sys

import torch
import torch.nn as nn


def load(path, has_label):
    xs, ys = [], []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            if has_label:
                xs.append([float(v) for v in row[:20]])
                ys.append(int(row[20]))
            else:
                xs.append([float(v) for v in row[:20]])
    x = torch.tensor(xs, dtype=torch.float32)
    y = torch.tensor(ys, dtype=torch.long) if has_label else None
    return x, y


def main():
    files = [("unlabeled.csv", False), ("train.csv", True), ("val.csv", True), ("test.csv", True)]
    data = {}
    for name, has_label in files:
        try:
            data[name] = load(name, has_label)
        except (OSError, ValueError, IndexError, StopIteration):
            print(f"error: cannot read {name}")
            return

    U, _ = data["unlabeled.csv"]
    Xtr, ytr = data["train.csv"]
    Xva, yva = data["val.csv"]
    Xte, yte = data["test.csv"]

    mu = U.mean(dim=0)
    sd = U.std(dim=0)
    sd = torch.where(sd > 0, sd, torch.ones_like(sd))
    U = (U - mu) / sd
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd
    Xte = (Xte - mu) / sd

    torch.manual_seed(0)
    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    mse = nn.MSELoss()

    # Pretraining on the unlabeled data
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)
    n = U.shape[0]
    for epoch in range(15):
        perm = torch.randperm(n)
        for start in range(0, n, 100):
            idx = perm[start:start + 100]
            opt.zero_grad()
            loss = mse(decoder(encoder(U[idx])), U[idx])
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(decoder(encoder(U)), U).item()
    print(f"recon={recon}")

    # Frozen encoder: its codes are fixed from here on
    for p in encoder.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        Htr = encoder(Xtr)
        Hva = encoder(Xva)
        Hte = encoder(Xte)

    torch.manual_seed(1)
    head = nn.Linear(8, 4)
    opt2 = torch.optim.Adam(head.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    def accuracy(H, y):
        with torch.no_grad():
            return (head(H).argmax(dim=1) == y).float().mean().item()

    best_val, best_epoch, best_test = -1.0, -1, None
    wait = 0
    m = Htr.shape[0]
    for epoch in range(60):
        perm = torch.randperm(m)
        for start in range(0, m, 20):
            idx = perm[start:start + 20]
            opt2.zero_grad()
            loss = loss_fn(head(Htr[idx]), ytr[idx])
            loss.backward()
            opt2.step()
        val_acc = accuracy(Hva, yva)
        if val_acc > best_val:
            best_val, best_epoch = val_acc, epoch
            best_test = accuracy(Hte, yte)
            wait = 0
        else:
            wait += 1
            if wait >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val}")
    print(f"test_acc={best_test}")


if __name__ == "__main__":
    sys.exit(main())
