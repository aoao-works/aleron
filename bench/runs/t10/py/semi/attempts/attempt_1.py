import sys

import numpy as np
import torch
import torch.nn as nn


FILES = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]


def load_csv(name):
    try:
        arr = np.loadtxt(name, delimiter=",", skiprows=1, ndmin=2, dtype=np.float64)
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[0] == 0:
        return None
    return arr


def main():
    data = {}
    for name in FILES:
        arr = load_csv(name)
        if arr is None:
            print(f"error: cannot read {name}")
            return
        data[name] = arr

    torch.manual_seed(0)
    np.random.seed(0)

    unl = data["unlabeled.csv"][:, :20]
    mu = unl.mean(axis=0)
    sd = unl.std(axis=0)
    sd[sd == 0] = 1.0

    def feats(arr):
        return torch.tensor((arr[:, :20] - mu) / sd, dtype=torch.float32)

    Xu = feats(unl)
    tr = data["train.csv"]
    va = data["val.csv"]
    te = data["test.csv"]
    Xtr, Xva, Xte = feats(tr), feats(va), feats(te)
    ytr = torch.tensor(tr[:, 20].astype(np.int64))
    yva = torch.tensor(va[:, 20].astype(np.int64))
    yte = torch.tensor(te[:, 20].astype(np.int64))

    # Autoencoder pretraining on unlabeled data.
    enc = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    mse = nn.MSELoss()
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.005)

    n_unl = Xu.shape[0]
    for _ in range(15):
        perm = torch.randperm(n_unl)
        for i in range(0, n_unl, 100):
            xb = Xu[perm[i:i + 100]]
            opt.zero_grad()
            loss = mse(dec(enc(xb)), xb)
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(dec(enc(Xu)), Xu).item()
    print(f"recon={recon:.6f}")

    # Freeze the encoder; train only the classifier head.
    for p in enc.parameters():
        p.requires_grad_(False)
    enc.eval()
    with torch.no_grad():
        Ztr = enc(Xtr)
        Zva = enc(Xva)
        Zte = enc(Xte)

    head = nn.Linear(8, 4)
    ce = nn.CrossEntropyLoss()
    head_opt = torch.optim.Adam(head.parameters(), lr=0.01)

    best_acc = -1.0
    best_epoch = 0
    best_test_acc = 0.0
    bad = 0
    n_tr = Ztr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, 20):
            idx = perm[i:i + 20]
            head_opt.zero_grad()
            loss = ce(head(Ztr[idx]), ytr[idx])
            loss.backward()
            head_opt.step()

        with torch.no_grad():
            val_acc = (head(Zva).argmax(dim=1) == yva).float().mean().item()
            if val_acc > best_acc:
                best_acc = val_acc
                best_epoch = epoch
                best_test_acc = (head(Zte).argmax(dim=1) == yte).float().mean().item()
                bad = 0
            else:
                bad += 1
                if bad >= 5:
                    break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_acc:.4f}")
    print(f"test_acc={best_test_acc:.4f}")


if __name__ == "__main__":
    sys.exit(main())
