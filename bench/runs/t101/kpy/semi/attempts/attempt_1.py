import numpy as np
import torch
import torch.nn as nn


def main():
    try:
        unl = np.loadtxt("unlabeled.csv", delimiter=",", skiprows=1)
    except OSError:
        print("error: cannot read unlabeled.csv")
        return
    try:
        tr = np.loadtxt("train.csv", delimiter=",", skiprows=1)
    except OSError:
        print("error: cannot read train.csv")
        return
    try:
        va = np.loadtxt("val.csv", delimiter=",", skiprows=1)
    except OSError:
        print("error: cannot read val.csv")
        return
    try:
        te = np.loadtxt("test.csv", delimiter=",", skiprows=1)
    except OSError:
        print("error: cannot read test.csv")
        return

    mu = unl.mean(axis=0)
    sd = unl.std(axis=0)
    Xu = torch.tensor((unl - mu) / sd, dtype=torch.float32)
    Xtr = torch.tensor((tr[:, 0:20] - mu[0:20]) / sd[0:20], dtype=torch.float32)
    ytr = torch.tensor(tr[:, 20], dtype=torch.long)
    Xva = torch.tensor((va[:, 0:20] - mu[0:20]) / sd[0:20], dtype=torch.float32)
    yva = torch.tensor(va[:, 20], dtype=torch.long)
    Xte = torch.tensor((te[:, 0:20] - mu[0:20]) / sd[0:20], dtype=torch.float32)
    yte = torch.tensor(te[:, 20], dtype=torch.long)

    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.005)
    loss_fn = nn.MSELoss()

    n_u = Xu.shape[0]
    for epoch in range(15):
        perm = torch.randperm(n_u)
        for i in range(0, n_u, 100):
            idx = perm[i:i + 100]
            batch = Xu[idx]
            loss = loss_fn(dec(enc(batch)), batch)
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = loss_fn(dec(enc(Xu)), Xu).item()
        Ztr = enc(Xtr)
        Zva = enc(Xva)
        Zte = enc(Xte)
    print(f"recon={recon:.6f}")

    head = nn.Linear(8, 4)
    opt2 = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()
    n_tr = Xtr.shape[0]
    best_acc = -1.0
    best_epoch = 0
    best_test = 0.0
    bad = 0
    for epoch in range(1, 61):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, 20):
            idx = perm[i:i + 20]
            loss = ce(head(Ztr[idx]), ytr[idx])
            opt2.zero_grad()
            loss.backward()
            opt2.step()
        with torch.no_grad():
            val_acc = (head(Zva).argmax(dim=1) == yva).float().mean().item()
            if val_acc > best_acc:
                best_acc = val_acc
                best_epoch = epoch
                best_test = (head(Zte).argmax(dim=1) == yte).float().mean().item()
                bad = 0
            else:
                bad += 1
                if bad >= 5:
                    break
    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_acc:.4f}")
    print(f"test_acc={best_test:.4f}")


main()
