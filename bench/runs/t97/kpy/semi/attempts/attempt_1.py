import numpy as np
import torch
import torch.nn as nn


def main():
    try:
        d_unl = np.loadtxt("unlabeled.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=20
    except OSError:
        print("error: cannot read unlabeled.csv")
        return
    try:
        d_tr = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=21
    except OSError:
        print("error: cannot read train.csv")
        return
    try:
        d_va = np.loadtxt("val.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=21
    except OSError:
        print("error: cannot read val.csv")
        return
    try:
        d_te = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=21
    except OSError:
        print("error: cannot read test.csv")
        return

    U = torch.tensor(d_unl[:, :20])
    mean = U.mean(dim=0)
    std = U.std(dim=0)
    U = (U - mean) / std

    tr = torch.tensor(d_tr)
    va = torch.tensor(d_va)
    te = torch.tensor(d_te)
    Xtr = (tr[:, :20] - mean) / std
    ytr = tr[:, 20].long()
    Xva = (va[:, :20] - mean) / std
    yva = va[:, 20].long()
    Xte = (te[:, :20] - mean) / std
    yte = te[:, 20].long()

    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=0.005)
    mse = nn.MSELoss()

    n = U.shape[0]
    for epoch in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            idx = perm[i:i + 100]
            xb = U[idx]
            loss = mse(decoder(encoder(xb)), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(decoder(encoder(U)), U)
    print("recon=%.6f" % recon.item())

    for p in encoder.parameters():
        p.requires_grad_(False)

    head = nn.Linear(8, 4)
    head_opt = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_epoch = 0
    best_test = 0.0
    bad = 0
    m = Xtr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(m)
        for i in range(0, m, 20):
            idx = perm[i:i + 20]
            with torch.no_grad():
                zb = encoder(Xtr[idx])
            loss = ce(head(zb), ytr[idx])
            head_opt.zero_grad()
            loss.backward()
            head_opt.step()

        with torch.no_grad():
            val_pred = head(encoder(Xva)).argmax(dim=1)
            val_acc = (val_pred == yva).float().mean().item()
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            bad = 0
            with torch.no_grad():
                test_pred = head(encoder(Xte)).argmax(dim=1)
                best_test = (test_pred == yte).float().mean().item()
        else:
            bad += 1
            if bad >= 5:
                break

    print("best_epoch=%d" % best_epoch)
    print("best_val_acc=%.4f" % best_acc)
    print("test_acc=%.4f" % best_test)


main()
