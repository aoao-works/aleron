import csv

import torch
from torch import nn

FILES = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]
N_FEAT = 20


def read_rows(name):
    with open(name, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header line
        rows = []
        for row in reader:
            if not row or all(c.strip() == "" for c in row):
                continue
            rows.append(row)
    return rows


def parse(rows, labeled):
    xs = []
    ys = []
    for row in rows:
        need = N_FEAT + 1 if labeled else N_FEAT
        if len(row) < need:
            raise ValueError("short row")
        xs.append([float(v) for v in row[:N_FEAT]])
        if labeled:
            ys.append(int(float(row[N_FEAT])))
    return xs, ys


def accuracy(logits, y):
    return (logits.argmax(dim=1) == y).float().mean().item()


def main():
    data = {}
    for name in FILES:
        try:
            rows = read_rows(name)
            data[name] = parse(rows, labeled=(name != "unlabeled.csv"))
        except (OSError, ValueError, StopIteration):
            print(f"error: cannot read {name}")
            return

    U = torch.tensor(data["unlabeled.csv"][0], dtype=torch.float32)
    Xtr = torch.tensor(data["train.csv"][0], dtype=torch.float32)
    ytr = torch.tensor(data["train.csv"][1], dtype=torch.long)
    Xva = torch.tensor(data["val.csv"][0], dtype=torch.float32)
    yva = torch.tensor(data["val.csv"][1], dtype=torch.long)
    Xte = torch.tensor(data["test.csv"][0], dtype=torch.float32)
    yte = torch.tensor(data["test.csv"][1], dtype=torch.long)

    # Standardize with the statistics of the unlabeled set.
    mean = U.mean(dim=0)
    std = U.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))
    U = (U - mean) / std
    Xtr = (Xtr - mean) / std
    Xva = (Xva - mean) / std
    Xte = (Xte - mean) / std

    # Autoencoder pretraining.
    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(N_FEAT, 32), nn.ReLU(), nn.Linear(32, 8))
    dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, N_FEAT))
    mse = nn.MSELoss()
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.005)
    n = U.shape[0]
    for _ in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            idx = perm[i:i + 100]
            xb = U[idx]
            opt.zero_grad()
            loss = mse(dec(enc(xb)), xb)
            loss.backward()
            opt.step()
    with torch.no_grad():
        recon = mse(dec(enc(U)), U).item()
    print(f"recon={recon:.6f}")

    # Frozen encoder, train a classification head on train.csv.
    for p in enc.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        Ftr = enc(Xtr)
        Fva = enc(Xva)
        Fte = enc(Xte)

    torch.manual_seed(0)
    head = nn.Linear(8, 4)
    ce = nn.CrossEntropyLoss()
    opt2 = torch.optim.Adam(head.parameters(), lr=0.01)
    ntr = Ftr.shape[0]

    best_acc = -1.0
    best_epoch = 0
    best_test = 0.0
    stale = 0
    for epoch in range(1, 61):
        perm = torch.randperm(ntr)
        for i in range(0, ntr, 20):
            idx = perm[i:i + 20]
            opt2.zero_grad()
            loss = ce(head(Ftr[idx]), ytr[idx])
            loss.backward()
            opt2.step()
        with torch.no_grad():
            val_acc = accuracy(head(Fva), yva)
            if val_acc > best_acc:
                best_acc = val_acc
                best_epoch = epoch
                best_test = accuracy(head(Fte), yte)
                stale = 0
            else:
                stale += 1
                if stale >= 5:
                    break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_acc:.4f}")
    print(f"test_acc={best_test:.4f}")


if __name__ == "__main__":
    main()
