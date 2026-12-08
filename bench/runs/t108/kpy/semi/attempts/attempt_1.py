import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)

ok = True
try:
    unl_raw = np.loadtxt("unlabeled.csv", delimiter=",", skiprows=1, dtype=np.float32)
except OSError:
    print("error: cannot read unlabeled.csv")
    ok = False
    unl_raw = np.zeros((2000, 21), dtype=np.float32)

try:
    train_raw = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
except OSError:
    print("error: cannot read train.csv")
    ok = False
    train_raw = np.zeros((100, 21), dtype=np.float32)

try:
    val_raw = np.loadtxt("val.csv", delimiter=",", skiprows=1, dtype=np.float32)
except OSError:
    print("error: cannot read val.csv")
    ok = False
    val_raw = np.zeros((200, 21), dtype=np.float32)

try:
    test_raw = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)
except OSError:
    print("error: cannot read test.csv")
    ok = False
    test_raw = np.zeros((300, 21), dtype=np.float32)

if ok:
    unl = torch.tensor(unl_raw[:, 0:20])
    mean = unl.mean(dim=0)
    std = unl.std(dim=0)
    unl = (unl - mean) / std

    xtr = (torch.tensor(train_raw[:, 0:20]) - mean) / std
    ytr = torch.tensor(train_raw[:, 20]).long()
    xva = (torch.tensor(val_raw[:, 0:20]) - mean) / std
    yva = torch.tensor(val_raw[:, 20]).long()
    xte = (torch.tensor(test_raw[:, 0:20]) - mean) / std
    yte = torch.tensor(test_raw[:, 20]).long()

    enc = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))

    # Pretraining: autoencoder on the unlabeled data.
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, lr=0.005)
    for epoch in range(15):
        perm = torch.randperm(2000)
        for i in range(0, 2000, 100):
            idx = perm[i:i + 100]
            xb = unl[idx]
            opt.zero_grad()
            loss = ((dec(enc(xb)) - xb) ** 2).mean()
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = ((dec(enc(unl)) - unl) ** 2).mean().item()
    print(f"recon={recon:.6f}")

    # Freeze the encoder; train only the classifier head.
    for p in enc.parameters():
        p.requires_grad_(False)

    head = nn.Linear(8, 4)
    hopt = torch.optim.Adam(head.parameters(), lr=0.01)

    best_acc = -1.0
    best_epoch = 0
    best_test = 0.0
    bad = 0
    for epoch in range(60):
        perm = torch.randperm(100)
        for i in range(0, 100, 20):
            idx = perm[i:i + 20]
            hopt.zero_grad()
            loss = nn.functional.cross_entropy(head(enc(xtr[idx])), ytr[idx])
            loss.backward()
            hopt.step()

        with torch.no_grad():
            va_pred = head(enc(xva)).argmax(dim=1)
            va_acc = (va_pred == yva).float().mean().item()

        if va_acc > best_acc:
            best_acc = va_acc
            best_epoch = epoch + 1
            with torch.no_grad():
                te_pred = head(enc(xte)).argmax(dim=1)
                best_test = (te_pred == yte).float().mean().item()
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_acc:.6f}")
    print(f"test_acc={best_test:.6f}")
