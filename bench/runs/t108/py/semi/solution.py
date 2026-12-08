import csv

import torch
import torch.nn as nn


def read_rows(name):
    """Return the numeric rows of a CSV file (header skipped), or None if it cannot be read."""
    try:
        with open(name, newline="") as f:
            reader = csv.reader(f)
            next(reader)  # header
            rows = []
            for r in reader:
                if not r or all(c.strip() == "" for c in r):
                    continue
                rows.append([float(v) for v in r])
        if not rows:
            return None
        return rows
    except (OSError, ValueError, StopIteration):
        return None


def accuracy(head, z, y):
    with torch.no_grad():
        pred = head(z).argmax(dim=1)
        return (pred == y).float().mean().item()


def main():
    names = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]
    data = {}
    for name in names:
        rows = read_rows(name)
        if rows is None:
            print(f"error: cannot read {name}")
            return
        data[name] = rows

    torch.manual_seed(0)

    # Standardize with the statistics of unlabeled.csv.
    u = torch.tensor(data["unlabeled.csv"], dtype=torch.float32)
    mean = u.mean(dim=0)
    std = u.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    u = (u - mean) / std

    def split_labeled(rows):
        t = torch.tensor(rows, dtype=torch.float32)
        x = (t[:, :20] - mean) / std
        y = t[:, 20].long()
        return x, y

    x_tr, y_tr = split_labeled(data["train.csv"])
    x_va, y_va = split_labeled(data["val.csv"])
    x_te, y_te = split_labeled(data["test.csv"])

    # Autoencoder pretraining.
    enc = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.005)
    mse = nn.MSELoss()
    n = u.shape[0]
    for _ in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            xb = u[perm[i:i + 100]]
            opt.zero_grad()
            loss = mse(dec(enc(xb)), xb)
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(dec(enc(u)), u).item()
    print(f"recon={recon:.6f}")

    # Frozen encoder: embed once, train only the head.
    for p in enc.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        z_tr = enc(x_tr)
        z_va = enc(x_va)
        z_te = enc(x_te)

    head = nn.Linear(8, 4)
    opt_h = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_epoch = 0
    best_test = 0.0
    bad = 0
    m = z_tr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(m)
        for i in range(0, m, 20):
            idx = perm[i:i + 20]
            opt_h.zero_grad()
            loss = ce(head(z_tr[idx]), y_tr[idx])
            loss.backward()
            opt_h.step()

        val_acc = accuracy(head, z_va, y_va)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_test = accuracy(head, z_te, y_te)
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_acc:.4f}")
    print(f"test_acc={best_test:.4f}")


if __name__ == "__main__":
    main()
