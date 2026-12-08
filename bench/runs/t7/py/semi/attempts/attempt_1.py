import sys

import numpy as np
import torch
import torch.nn as nn


def load(name, has_label):
    try:
        data = np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    except Exception as e:
        print(f"error: cannot read {name} ({type(e).__name__})")
        return None
    if data.shape[0] == 0 or data.shape[1] != (21 if has_label else 20):
        print(f"error: cannot read {name} (unexpected shape {data.shape})")
        return None
    return data


def main():
    torch.manual_seed(0)
    np.random.seed(0)

    specs = [("unlabeled.csv", False), ("train.csv", True), ("val.csv", True), ("test.csv", True)]
    loaded = {}
    for name, has_label in specs:
        d = load(name, has_label)
        if d is None:
            return 0
        loaded[name] = d

    unl = loaded["unlabeled.csv"]
    mean = unl.mean(axis=0)
    std = unl.std(axis=0)
    std[std == 0] = 1.0

    def feats(a):
        return torch.tensor((a[:, :20] - mean) / std, dtype=torch.float32)

    def labels(a):
        return torch.tensor(a[:, 20].astype(np.int64), dtype=torch.long)

    Xu = feats(unl)
    Xtr, ytr = feats(loaded["train.csv"]), labels(loaded["train.csv"])
    Xva, yva = feats(loaded["val.csv"]), labels(loaded["val.csv"])
    Xte, yte = feats(loaded["test.csv"]), labels(loaded["test.csv"])

    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))

    # Pretraining
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)
    mse = nn.MSELoss()
    n = Xu.shape[0]
    for _ in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            xb = Xu[perm[i:i + 100]]
            opt.zero_grad()
            loss = mse(decoder(encoder(xb)), xb)
            loss.backward()
            opt.step()
    with torch.no_grad():
        recon = mse(decoder(encoder(Xu)), Xu).item()
    print(f"recon={recon:.6f}")

    # Freeze encoder
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder.eval()

    head = nn.Linear(8, 4)
    hopt = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    with torch.no_grad():
        Ztr = encoder(Xtr)
        Zva = encoder(Xva)
        Zte = encoder(Xte)

    def acc(Z, y):
        with torch.no_grad():
            return (head(Z).argmax(dim=1) == y).float().mean().item()

    best_acc = -1.0
    best_epoch = 0
    best_test = 0.0
    since = 0
    m = Ztr.shape[0]
    for epoch in range(1, 61):
        head.train()
        perm = torch.randperm(m)
        for i in range(0, m, 20):
            idx = perm[i:i + 20]
            hopt.zero_grad()
            loss = ce(head(Ztr[idx]), ytr[idx])
            loss.backward()
            hopt.step()
        head.eval()
        va = acc(Zva, yva)
        if va > best_acc:
            best_acc = va
            best_epoch = epoch
            best_test = acc(Zte, yte)
            since = 0
        else:
            since += 1
            if since >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_acc:.4f}")
    print(f"test_acc={best_test:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
