import csv

import torch
import torch.nn as nn


def load(name, has_label):
    with open(name, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header line
        feats = []
        labels = []
        for row in reader:
            if not row:
                continue
            feats.append([float(v) for v in row[:20]])
            if has_label:
                labels.append(int(row[20]))
    x = torch.tensor(feats, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long) if has_label else None
    return x, y


def main():
    names = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]
    loaded = {}
    for name in names:
        try:
            loaded[name] = load(name, name != "unlabeled.csv")
        except Exception:
            print(f"error: cannot read {name}")
            return

    U, _ = loaded["unlabeled.csv"]
    mean = U.mean(dim=0)
    std = U.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))

    def standardize(x):
        return (x - mean) / std

    U = standardize(U)
    Xtr, ytr = loaded["train.csv"]
    Xva, yva = loaded["val.csv"]
    Xte, yte = loaded["test.csv"]
    Xtr, Xva, Xte = standardize(Xtr), standardize(Xva), standardize(Xte)

    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    mse = nn.MSELoss()
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.005)

    n = U.shape[0]
    for _ in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            xb = U[perm[i:i + 100]]
            opt.zero_grad()
            loss = mse(dec(enc(xb)), xb)
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(dec(enc(U)), U).item()
    print(f"recon={recon:.6f}")

    # Encoder is frozen from here on: embed every set once.
    for p in enc.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        Ztr = enc(Xtr)
        Zva = enc(Xva)
        Zte = enc(Xte)

    head = nn.Linear(8, 4)
    ce = nn.CrossEntropyLoss()
    opt_h = torch.optim.Adam(head.parameters(), lr=0.01)

    def accuracy(Z, y):
        with torch.no_grad():
            pred = head(Z).argmax(dim=1)
            return (pred == y).float().mean().item()

    best_val = -1.0
    best_epoch = 0
    best_test = 0.0
    since_best = 0
    m = Ztr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(m)
        for i in range(0, m, 20):
            idx = perm[i:i + 20]
            opt_h.zero_grad()
            loss = ce(head(Ztr[idx]), ytr[idx])
            loss.backward()
            opt_h.step()
        va = accuracy(Zva, yva)
        if va > best_val:
            best_val = va
            best_epoch = epoch
            best_test = accuracy(Zte, yte)
            since_best = 0
        else:
            since_best += 1
            if since_best >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val:.4f}")
    print(f"test_acc={best_test:.4f}")


if __name__ == "__main__":
    main()
