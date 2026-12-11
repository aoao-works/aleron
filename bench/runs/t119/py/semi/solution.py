import csv
import sys

import torch
import torch.nn as nn


def read_csv(name):
    try:
        with open(name, newline="") as f:
            reader = csv.reader(f)
            next(reader)  # header
            rows = [[float(v) for v in row] for row in reader if row]
        return torch.tensor(rows, dtype=torch.float32)
    except Exception:
        print(f"error: cannot read {name}")
        sys.exit(0)


def accuracy(logits, y):
    return (logits.argmax(dim=1) == y).float().mean().item()


def main():
    U = read_csv("unlabeled.csv")
    tr = read_csv("train.csv")
    va = read_csv("val.csv")
    te = read_csv("test.csv")

    mu = U.mean(dim=0)
    sd = U.std(dim=0, unbiased=False)
    sd[sd == 0] = 1.0
    U = (U - mu) / sd

    Xtr, ytr = (tr[:, :20] - mu) / sd, tr[:, 20].long()
    Xva, yva = (va[:, :20] - mu) / sd, va[:, 20].long()
    Xte, yte = (te[:, :20] - mu) / sd, te[:, 20].long()

    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    mse = nn.MSELoss()

    # Pretraining on unlabeled data.
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.005)
    n = U.shape[0]
    for _ in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            batch = U[perm[i:i + 100]]
            opt.zero_grad()
            loss = mse(dec(enc(batch)), batch)
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(dec(enc(U)), U).item()
    print(f"recon={recon}")

    # Frozen encoder: precompute features, train only the head.
    for p in enc.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        Htr, Hva, Hte = enc(Xtr), enc(Xva), enc(Xte)

    torch.manual_seed(1)
    head = nn.Linear(8, 4)
    opt2 = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    best_val = -1.0
    best_epoch = -1
    best_test = 0.0
    bad = 0
    m = Htr.shape[0]
    for epoch in range(60):
        perm = torch.randperm(m)
        for i in range(0, m, 20):
            idx = perm[i:i + 20]
            opt2.zero_grad()
            loss = ce(head(Htr[idx]), ytr[idx])
            loss.backward()
            opt2.step()

        with torch.no_grad():
            val_acc = accuracy(head(Hva), yva)
            if val_acc > best_val:
                best_val = val_acc
                best_epoch = epoch
                best_test = accuracy(head(Hte), yte)
                bad = 0
            else:
                bad += 1
        if bad >= 5:
            break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val}")
    print(f"test_acc={best_test}")


main()
