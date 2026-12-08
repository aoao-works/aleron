import csv

import torch
import torch.nn as nn

FILES = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]


def read_rows(name):
    rows = []
    with open(name, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header line
        for row in reader:
            if not row or all(c.strip() == "" for c in row):
                continue
            rows.append([float(v) for v in row])
    return rows


def accuracy(model, z, y):
    with torch.no_grad():
        return (model(z).argmax(dim=1) == y).float().mean().item()


def main():
    data = {}
    for name in FILES:
        try:
            data[name] = read_rows(name)
        except (OSError, ValueError, StopIteration):
            print(f"error: cannot read {name}")
            return

    # Standardize with the statistics of unlabeled.csv.
    unl = torch.tensor(data["unlabeled.csv"], dtype=torch.float32)[:, :20]
    mean = unl.mean(dim=0)
    std = unl.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))

    def split(name):
        t = torch.tensor(data[name], dtype=torch.float32)
        x = (t[:, :20] - mean) / std
        y = t[:, 20].long()
        return x, y

    U = (unl - mean) / std
    Xtr, ytr = split("train.csv")
    Xva, yva = split("val.csv")
    Xte, yte = split("test.csv")

    # Pretraining: autoencoder on the unlabeled data.
    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.005)
    mse = nn.MSELoss()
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

    # Classifier: frozen encoder, train only the head.
    for p in enc.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        Ztr = enc(Xtr)
        Zva = enc(Xva)
        Zte = enc(Xte)

    torch.manual_seed(1)
    head = nn.Linear(8, 4)
    head_opt = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    best_val = -1.0
    best_epoch = 0
    best_test = 0.0
    bad = 0
    ntr = Ztr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(ntr)
        for i in range(0, ntr, 20):
            idx = perm[i:i + 20]
            head_opt.zero_grad()
            loss = ce(head(Ztr[idx]), ytr[idx])
            loss.backward()
            head_opt.step()
        val_acc = accuracy(head, Zva, yva)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_test = accuracy(head, Zte, yte)
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val:.4f}")
    print(f"test_acc={best_test:.4f}")


if __name__ == "__main__":
    main()
