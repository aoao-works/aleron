import csv

import numpy as np
import torch
import torch.nn as nn

FILES = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]
N_FEAT = 20


def read_csv(name):
    """Return a 2-D float64 array (header skipped), or None if the file cannot be read."""
    try:
        with open(name, newline="") as f:
            reader = csv.reader(f)
            next(reader)  # header
            rows = [[float(v) for v in r] for r in reader if r]
        arr = np.array(rows, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return None
        return arr
    except Exception:
        return None


def accuracy(head, encoder, X, y):
    with torch.no_grad():
        pred = head(encoder(X)).argmax(dim=1)
        return (pred == y).sum().item() / len(y)


def main():
    data = {}
    for name in FILES:
        arr = read_csv(name)
        if arr is None:
            print(f"error: cannot read {name}")
            return
        data[name] = arr

    U = data["unlabeled.csv"]
    if U.shape[1] != N_FEAT:
        print("error: cannot read unlabeled.csv")
        return

    # Standardize with the statistics of the unlabeled set.
    mu = U.mean(axis=0)
    sd = U.std(axis=0)
    sd[sd == 0] = 1.0

    def feats(arr):
        return torch.tensor(((arr[:, :N_FEAT] - mu) / sd).astype(np.float32))

    def labels(arr):
        return torch.tensor(arr[:, N_FEAT].astype(np.int64))

    Xu = feats(U)
    Xtr, ytr = feats(data["train.csv"]), labels(data["train.csv"])
    Xva, yva = feats(data["val.csv"]), labels(data["val.csv"])
    Xte, yte = feats(data["test.csv"]), labels(data["test.csv"])

    torch.manual_seed(0)

    # Autoencoder pretraining.
    encoder = nn.Sequential(nn.Linear(N_FEAT, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, N_FEAT))
    mse = nn.MSELoss()
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)

    n_u = Xu.shape[0]
    for _ in range(15):
        perm = torch.randperm(n_u)
        for i in range(0, n_u, 100):
            xb = Xu[perm[i:i + 100]]
            loss = mse(decoder(encoder(xb)), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(decoder(encoder(Xu)), Xu).item()
    print(f"recon={recon:.6f}")

    # Freeze the encoder; train only the classifier head.
    for p in encoder.parameters():
        p.requires_grad_(False)
    head = nn.Linear(8, 4)
    ce = nn.CrossEntropyLoss()
    opt2 = torch.optim.Adam(head.parameters(), lr=0.01)

    n_tr = Xtr.shape[0]
    best_val = -1.0
    best_epoch = 0
    best_test = 0.0
    bad = 0
    for epoch in range(1, 61):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, 20):
            idx = perm[i:i + 20]
            with torch.no_grad():
                h = encoder(Xtr[idx])
            loss = ce(head(h), ytr[idx])
            opt2.zero_grad()
            loss.backward()
            opt2.step()

        va = accuracy(head, encoder, Xva, yva)
        if va > best_val:
            best_val = va
            best_epoch = epoch
            best_test = accuracy(head, encoder, Xte, yte)
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val:.6f}")
    print(f"test_acc={best_test:.6f}")


if __name__ == "__main__":
    main()
