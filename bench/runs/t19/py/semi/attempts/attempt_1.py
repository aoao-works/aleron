import csv
import sys

import numpy as np
import torch
import torch.nn as nn

N_FEAT = 20


def load(filename, labeled):
    with open(filename, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    feat_idx = [header.index("x%d" % i) for i in range(N_FEAT)]
    lab_idx = header.index("label") if labeled else None
    X, y = [], []
    for r in rows[1:]:
        if not r or all(not c.strip() for c in r):
            continue
        X.append([float(r[i]) for i in feat_idx])
        if labeled:
            y.append(int(float(r[lab_idx])))
    X = np.asarray(X, dtype=np.float64).reshape(-1, N_FEAT)
    if labeled:
        return X, np.asarray(y, dtype=np.int64)
    return X, None


def main():
    data = {}
    for name, labeled in (("unlabeled.csv", False), ("train.csv", True),
                          ("val.csv", True), ("test.csv", True)):
        try:
            data[name] = load(name, labeled)
        except Exception as e:
            print("error: cannot read %s (%s)" % (name, type(e).__name__))
            return 0

    torch.manual_seed(0)
    np.random.seed(0)

    Xu = data["unlabeled.csv"][0]
    mean = Xu.mean(axis=0)
    std = Xu.std(axis=0)
    std[std == 0] = 1.0

    def prep(X):
        return torch.tensor((X - mean) / std, dtype=torch.float32)

    xu = prep(Xu)
    xtr, ytr = prep(data["train.csv"][0]), torch.tensor(data["train.csv"][1])
    xva, yva = prep(data["val.csv"][0]), torch.tensor(data["val.csv"][1])
    xte, yte = prep(data["test.csv"][0]), torch.tensor(data["test.csv"][1])

    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))

    # Pretraining
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)
    mse = nn.MSELoss()
    n = xu.shape[0]
    for _ in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            xb = xu[perm[i:i + 100]]
            opt.zero_grad()
            loss = mse(decoder(encoder(xb)), xb)
            loss.backward()
            opt.step()
    with torch.no_grad():
        recon = mse(decoder(encoder(xu)), xu).item()
    print("recon=%.6f" % recon)

    # Freeze encoder
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder.eval()
    with torch.no_grad():
        ftr = encoder(xtr)
        fva = encoder(xva)
        fte = encoder(xte)

    head = nn.Linear(8, 4)
    hopt = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    def acc(f, y):
        with torch.no_grad():
            return (head(f).argmax(dim=1) == y).float().mean().item()

    best_acc = -1.0
    best_epoch = 0
    best_test = 0.0
    bad = 0
    m = ftr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(m)
        for i in range(0, m, 20):
            idx = perm[i:i + 20]
            hopt.zero_grad()
            loss = ce(head(ftr[idx]), ytr[idx])
            loss.backward()
            hopt.step()
        va = acc(fva, yva)
        if va > best_acc:
            best_acc = va
            best_epoch = epoch
            best_test = acc(fte, yte)
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break

    print("best_epoch=%d" % best_epoch)
    print("best_val_acc=%.4f" % best_acc)
    print("test_acc=%.4f" % best_test)
    return 0


if __name__ == "__main__":
    sys.exit(main())
