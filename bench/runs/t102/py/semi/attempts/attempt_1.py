import csv

import torch
import torch.nn as nn

FILES = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]


def load(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row or all(c.strip() == "" for c in row):
                continue
            rows.append([float(v) for v in row])
    return rows


def main():
    data = {}
    for name in FILES:
        try:
            data[name] = load(name)
        except (OSError, ValueError, StopIteration):
            print(f"error: cannot read {name}")
            return

    torch.manual_seed(0)

    unl = torch.tensor([r[:20] for r in data["unlabeled.csv"]], dtype=torch.float32)
    mean = unl.mean(dim=0)
    std = unl.std(dim=0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    xu = (unl - mean) / std

    def split(rows):
        x = torch.tensor([r[:20] for r in rows], dtype=torch.float32)
        y = torch.tensor([int(r[20]) for r in rows], dtype=torch.long)
        return (x - mean) / std, y

    x_tr, y_tr = split(data["train.csv"])
    x_va, y_va = split(data["val.csv"])
    x_te, y_te = split(data["test.csv"])

    enc = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    mse = nn.MSELoss()

    # Pretraining: autoencoder on the unlabeled data.
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.005)
    n_u = xu.shape[0]
    for _ in range(15):
        perm = torch.randperm(n_u)
        for i in range(0, n_u, 100):
            xb = xu[perm[i:i + 100]]
            loss = mse(dec(enc(xb)), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(dec(enc(xu)), xu).item()
    print(f"recon={recon:.6f}")

    # Frozen encoder: precompute features, train only the classifier head.
    for p in enc.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        f_tr = enc(x_tr)
        f_va = enc(x_va)
        f_te = enc(x_te)

    head = nn.Linear(8, 4)
    ce = nn.CrossEntropyLoss()
    opt_h = torch.optim.Adam(head.parameters(), lr=0.01)

    best_val = -1.0
    best_epoch = 0
    best_test = 0.0
    wait = 0
    n_tr = f_tr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, 20):
            idx = perm[i:i + 20]
            loss = ce(head(f_tr[idx]), y_tr[idx])
            opt_h.zero_grad()
            loss.backward()
            opt_h.step()

        with torch.no_grad():
            val_acc = (head(f_va).argmax(dim=1) == y_va).float().mean().item()
            if val_acc > best_val:
                best_val = val_acc
                best_epoch = epoch
                best_test = (head(f_te).argmax(dim=1) == y_te).float().mean().item()
                wait = 0
            else:
                wait += 1
                if wait >= 5:
                    break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val:.4f}")
    print(f"test_acc={best_test:.4f}")


if __name__ == "__main__":
    main()
