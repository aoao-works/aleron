import csv
import sys

import torch
import torch.nn as nn


def read_rows(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        return [row for row in reader if row]


def main():
    files = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]
    rows = {}
    for name in files:
        try:
            rows[name] = read_rows(name)
        except OSError:
            print(f"error: cannot read {name}")
            return

    U = torch.tensor([[float(v) for v in r[:20]] for r in rows["unlabeled.csv"]], dtype=torch.float32)

    def split_xy(name):
        data = rows[name]
        X = torch.tensor([[float(v) for v in r[:20]] for r in data], dtype=torch.float32)
        y = torch.tensor([int(r[20]) for r in data], dtype=torch.long)
        return X, y

    Xtr, ytr = split_xy("train.csv")
    Xva, yva = split_xy("val.csv")
    Xte, yte = split_xy("test.csv")

    mu = U.mean(dim=0)
    sd = U.std(dim=0).clamp_min(1e-8)
    U = (U - mu) / sd
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd
    Xte = (Xte - mu) / sd

    torch.manual_seed(0)
    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))

    # Pretraining on unlabeled data
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)
    mse = nn.MSELoss()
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

    # Frozen encoder features for the classifier
    with torch.no_grad():
        Ftr = encoder(Xtr)
        Fva = encoder(Xva)
        Fte = encoder(Xte)

    head = nn.Linear(8, 4)
    head_opt = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    best_val = -1.0
    best_epoch = -1
    best_test = 0.0
    bad = 0
    m = Ftr.shape[0]
    for epoch in range(60):
        perm = torch.randperm(m)
        for start in range(0, m, 20):
            idx = perm[start:start + 20]
            head_opt.zero_grad()
            loss = ce(head(Ftr[idx]), ytr[idx])
            loss.backward()
            head_opt.step()

        with torch.no_grad():
            val_acc = (head(Fva).argmax(dim=1) == yva).float().mean().item()
            if val_acc > best_val:
                best_val = val_acc
                best_epoch = epoch
                best_test = (head(Fte).argmax(dim=1) == yte).float().mean().item()
                bad = 0
            else:
                bad += 1
                if bad >= 5:
                    break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val}")
    print(f"test_acc={best_test}")


if __name__ == "__main__":
    sys.exit(main())
