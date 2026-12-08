import numpy as np
import torch
import torch.nn as nn


def main():
    try:
        unl_np = np.loadtxt("unlabeled.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=20
    except OSError:
        print("error: cannot read unlabeled.csv")
        return
    try:
        tr_np = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=21
    except OSError:
        print("error: cannot read train.csv")
        return
    try:
        va_np = np.loadtxt("val.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=21
    except OSError:
        print("error: cannot read val.csv")
        return
    try:
        te_np = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=21
    except OSError:
        print("error: cannot read test.csv")
        return

    unl = torch.tensor(unl_np[:, :20])
    mean = unl.mean(dim=0)
    std = unl.std(dim=0)
    U = (unl - mean) / std

    tr = torch.tensor(tr_np)
    va = torch.tensor(va_np)
    te = torch.tensor(te_np)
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
    loss_fn = nn.MSELoss()

    for epoch in range(15):
        perm = torch.randperm(2000)
        for start in range(0, 2000, 100):
            batch = U[perm[start:start + 100]]
            loss = loss_fn(decoder(encoder(batch)), batch)
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = loss_fn(decoder(encoder(U)), U).item()
    print(f"recon={recon:.6f}")

    for p in encoder.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        Ztr = encoder(Xtr)
        Zva = encoder(Xva)
        Zte = encoder(Xte)

    head = nn.Linear(8, 4)
    head_opt = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    best_val = -1.0
    best_epoch = 0
    test_at_best = 0.0
    stale = 0
    for epoch in range(1, 61):
        perm = torch.randperm(100)
        for start in range(0, 100, 20):
            idx = perm[start:start + 20]
            loss = ce(head(Ztr[idx]), ytr[idx])
            head_opt.zero_grad()
            loss.backward()
            head_opt.step()
        with torch.no_grad():
            val_acc = (head(Zva).argmax(dim=1) == yva).float().mean().item()
            test_acc = (head(Zte).argmax(dim=1) == yte).float().mean().item()
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            test_at_best = test_acc
            stale = 0
        else:
            stale += 1
            if stale >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val:.4f}")
    print(f"test_acc={test_at_best:.4f}")


if __name__ == "__main__":
    main()
