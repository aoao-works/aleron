import csv

import torch
import torch.nn as nn


N_FEAT = 20


def read_rows(name, labeled):
    """Return (features, labels) or None if the file cannot be read."""
    try:
        feats = []
        labels = []
        with open(name, newline="") as f:
            reader = csv.reader(f)
            next(reader)  # header
            for row in reader:
                if not row or all(c.strip() == "" for c in row):
                    continue
                feats.append([float(c) for c in row[:N_FEAT]])
                if labeled:
                    labels.append(int(float(row[N_FEAT])))
        if labeled:
            return feats, labels
        return feats, None
    except Exception:
        return None


def main():
    names = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]
    data = {}
    for name in names:
        res = read_rows(name, labeled=(name != "unlabeled.csv"))
        if res is None:
            print(f"error: cannot read {name}")
            return
        data[name] = res

    torch.manual_seed(0)

    xu = torch.tensor(data["unlabeled.csv"][0], dtype=torch.float32)
    mu = xu.mean(dim=0)
    sd = xu.std(dim=0, unbiased=False)
    sd = torch.where(sd == 0, torch.ones_like(sd), sd)

    def prep(name):
        x = torch.tensor(data[name][0], dtype=torch.float32)
        y = torch.tensor(data[name][1], dtype=torch.long)
        return (x - mu) / sd, y

    xu = (xu - mu) / sd
    xtr, ytr = prep("train.csv")
    xva, yva = prep("val.csv")
    xte, yte = prep("test.csv")

    enc = nn.Sequential(nn.Linear(N_FEAT, 32), nn.ReLU(), nn.Linear(32, 8))
    dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, N_FEAT))

    # Pretraining: autoencoder reconstruction on the unlabeled data.
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, lr=0.005)
    mse = nn.MSELoss()
    n_u = xu.shape[0]
    for _ in range(15):
        perm = torch.randperm(n_u)
        for i in range(0, n_u, 100):
            idx = perm[i:i + 100]
            xb = xu[idx]
            loss = mse(dec(enc(xb)), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(dec(enc(xu)), xu).item()
    print(f"recon={recon:.6f}")

    # Classifier: frozen encoder, train only the head on train.csv.
    for p in enc.parameters():
        p.requires_grad_(False)
    head = nn.Linear(8, 4)
    opt2 = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    with torch.no_grad():
        ztr = enc(xtr)
        zva = enc(xva)
        zte = enc(xte)

    n_tr = ztr.shape[0]
    best_val = -1.0
    best_epoch = 0
    best_test = 0.0
    bad = 0
    for ep in range(1, 61):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, 20):
            idx = perm[i:i + 20]
            loss = ce(head(ztr[idx]), ytr[idx])
            opt2.zero_grad()
            loss.backward()
            opt2.step()

        with torch.no_grad():
            val_acc = (head(zva).argmax(dim=1) == yva).float().mean().item()
            test_acc = (head(zte).argmax(dim=1) == yte).float().mean().item()

        if val_acc > best_val:
            best_val = val_acc
            best_epoch = ep
            best_test = test_acc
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
