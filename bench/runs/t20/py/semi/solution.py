import csv
import sys

import numpy as np
import torch
import torch.nn as nn


def read_csv(name, has_label):
    try:
        with open(name, newline="") as f:
            rows = list(csv.reader(f))
        header = rows[0]
        data = [r for r in rows[1:] if r and any(c.strip() for c in r)]
        if has_label:
            li = header.index("label")
            fi = [i for i in range(len(header)) if i != li]
            X = np.array([[float(r[i]) for i in fi] for r in data], dtype=np.float32)
            y = np.array([int(float(r[li])) for r in data], dtype=np.int64)
            return X, y
        X = np.array([[float(c) for c in r] for r in data], dtype=np.float32)
        return X, None
    except Exception as e:
        print(f"error: cannot read {name} ({type(e).__name__})")
        return None


def main():
    torch.manual_seed(0)
    np.random.seed(0)

    loaded = {}
    for name, has_label in (("unlabeled.csv", False), ("train.csv", True),
                            ("val.csv", True), ("test.csv", True)):
        r = read_csv(name, has_label)
        if r is None:
            return
        loaded[name] = r

    Xu = loaded["unlabeled.csv"][0]
    Xtr, ytr = loaded["train.csv"]
    Xva, yva = loaded["val.csv"]
    Xte, yte = loaded["test.csv"]

    mean = Xu.mean(axis=0)
    std = Xu.std(axis=0)
    std[std == 0] = 1.0

    def norm(X):
        return torch.tensor((X - mean) / std, dtype=torch.float32)

    Xu_t, Xtr_t, Xva_t, Xte_t = norm(Xu), norm(Xtr), norm(Xva), norm(Xte)
    ytr_t = torch.tensor(ytr)
    yva_t = torch.tensor(yva)
    yte_t = torch.tensor(yte)

    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))

    # Pretraining
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=0.005)
    mse = nn.MSELoss()
    n = Xu_t.shape[0]
    for _ in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            idx = perm[i:i + 100]
            xb = Xu_t[idx]
            opt.zero_grad()
            loss = mse(decoder(encoder(xb)), xb)
            loss.backward()
            opt.step()
    with torch.no_grad():
        recon = mse(decoder(encoder(Xu_t)), Xu_t).item()
    print(f"recon={recon:.6f}")

    # Freeze encoder
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder.eval()
    with torch.no_grad():
        Ztr = encoder(Xtr_t)
        Zva = encoder(Xva_t)
        Zte = encoder(Xte_t)

    head = nn.Linear(8, 4)
    opt = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    def acc(Z, y):
        with torch.no_grad():
            return (head(Z).argmax(dim=1) == y).float().mean().item()

    best_val = -1.0
    best_epoch = 0
    best_test = 0.0
    since = 0
    m = Ztr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(m)
        for i in range(0, m, 20):
            idx = perm[i:i + 20]
            opt.zero_grad()
            loss = ce(head(Ztr[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        va = acc(Zva, yva_t)
        if va > best_val:
            best_val = va
            best_epoch = epoch
            best_test = acc(Zte, yte_t)
            since = 0
        else:
            since += 1
            if since >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val:.4f}")
    print(f"test_acc={best_test:.4f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"error: {type(e).__name__}: {e}")
        sys.exit(1)
