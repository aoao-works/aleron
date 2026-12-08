import csv

import torch
from torch import nn


def read_rows(filename):
    """Return the data rows (header skipped) as lists of strings, or None on failure."""
    try:
        with open(filename, newline="") as f:
            reader = csv.reader(f)
            next(reader)  # header
            rows = [r for r in reader if r]
        return rows
    except Exception:
        return None


def to_xy(rows, has_label):
    xs = []
    ys = []
    for r in rows:
        if has_label:
            xs.append([float(v) for v in r[:20]])
            ys.append(int(float(r[20])))
        else:
            xs.append([float(v) for v in r[:20]])
    X = torch.tensor(xs, dtype=torch.float32)
    if has_label:
        y = torch.tensor(ys, dtype=torch.long)
        return X, y
    return X


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
        return (pred == y).float().mean().item()


def main():
    names = {
        "unlabeled": "unlabeled.csv",
        "train": "train.csv",
        "val": "val.csv",
        "test": "test.csv",
    }

    raw = {}
    for key in ["unlabeled", "train", "val", "test"]:
        rows = read_rows(names[key])
        if rows is None:
            print(f"error: cannot read {names[key]}")
            return
        raw[key] = rows

    U = to_xy(raw["unlabeled"], has_label=False)
    X_tr, y_tr = to_xy(raw["train"], has_label=True)
    X_va, y_va = to_xy(raw["val"], has_label=True)
    X_te, y_te = to_xy(raw["test"], has_label=True)

    # Standardize with statistics of the unlabeled set.
    mean = U.mean(dim=0)
    std = U.std(dim=0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    U = (U - mean) / std
    X_tr = (X_tr - mean) / std
    X_va = (X_va - mean) / std
    X_te = (X_te - mean) / std

    torch.manual_seed(0)

    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))

    # Pretraining: autoencoder reconstruction on the unlabeled data.
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=0.005)
    loss_fn = nn.MSELoss()
    n_u = U.shape[0]
    for epoch in range(15):
        perm = torch.randperm(n_u)
        for i in range(0, n_u, 100):
            idx = perm[i:i + 100]
            xb = U[idx]
            opt.zero_grad()
            loss = loss_fn(decoder(encoder(xb)), xb)
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = loss_fn(decoder(encoder(U)), U).item()
    print(f"recon={recon:.6f}")

    # Freeze the encoder; it is only used to compute features from here on.
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder.eval()

    with torch.no_grad():
        Z_tr = encoder(X_tr)
        Z_va = encoder(X_va)
        Z_te = encoder(X_te)

    head = nn.Linear(8, 4)
    head_opt = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_epoch = 0
    best_test_acc = 0.0
    bad_epochs = 0
    n_tr = Z_tr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, 20):
            idx = perm[i:i + 20]
            head_opt.zero_grad()
            loss = ce(head(Z_tr[idx]), y_tr[idx])
            loss.backward()
            head_opt.step()

        val_acc = accuracy(head, Z_va, y_va)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_test_acc = accuracy(head, Z_te, y_te)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_acc:.4f}")
    print(f"test_acc={best_test_acc:.4f}")


if __name__ == "__main__":
    main()
