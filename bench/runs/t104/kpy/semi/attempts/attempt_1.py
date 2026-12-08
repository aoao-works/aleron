import csv

import torch
import torch.nn as nn

FILES = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]


def read_rows(name):
    with open(name, newline="") as f:
        rows = list(csv.reader(f))
    return [[float(v) for v in row] for row in rows[1:] if row]


def main():
    data = {}
    for name in FILES:
        try:
            data[name] = read_rows(name)
        except OSError:
            print(f"error: cannot read {name}")
            return

    torch.manual_seed(0)

    unl = torch.tensor(data["unlabeled.csv"], dtype=torch.float32)
    mean = unl.mean(dim=0)
    std = unl.std(dim=0)
    unl = (unl - mean) / std

    labeled = {}
    for name in ["train.csv", "val.csv", "test.csv"]:
        t = torch.tensor(data[name], dtype=torch.float32)
        x = (t[:, :20] - mean) / std
        y = t[:, 20].long()
        labeled[name] = (x, y)
    x_tr, y_tr = labeled["train.csv"]
    x_va, y_va = labeled["val.csv"]
    x_te, y_te = labeled["test.csv"]

    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    mse = nn.MSELoss()
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=0.005)

    n = unl.shape[0]
    for epoch in range(15):
        perm = torch.randperm(n)
        for start in range(0, n, 100):
            xb = unl[perm[start:start + 100]]
            loss = mse(decoder(encoder(xb)), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(decoder(encoder(unl)), unl).item()
    print(f"recon={recon:.6f}")

    for p in encoder.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        z_tr = encoder(x_tr)
        z_va = encoder(x_va)
        z_te = encoder(x_te)

    head = nn.Linear(8, 4)
    head_opt = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_epoch = 0
    best_test = 0.0
    bad = 0
    n_tr = z_tr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, 20):
            idx = perm[start:start + 20]
            loss = ce(head(z_tr[idx]), y_tr[idx])
            head_opt.zero_grad()
            loss.backward()
            head_opt.step()
        with torch.no_grad():
            val_acc = (head(z_va).argmax(dim=1) == y_va).float().mean().item()
            test_acc = (head(z_te).argmax(dim=1) == y_te).float().mean().item()
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_test = test_acc
            bad = 0
        else:
            bad += 1
            if bad == 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_acc:.4f}")
    print(f"test_acc={best_test:.4f}")


if __name__ == "__main__":
    main()
