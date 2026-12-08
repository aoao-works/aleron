import csv

import numpy as np
import torch
from torch import nn

NUM_FEATURES = 20


def load_rows(name):
    with open(name, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [r for r in reader if any(c.strip() for c in r)]
    return rows


def parse_features(rows):
    return np.array([[float(v) for v in r[:NUM_FEATURES]] for r in rows], dtype=np.float64)


def parse_labels(rows):
    return np.array([int(float(r[NUM_FEATURES])) for r in rows], dtype=np.int64)


def main():
    names = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]
    rows = {}
    for name in names:
        try:
            rows[name] = load_rows(name)
            if name == "unlabeled.csv":
                X_unl = parse_features(rows[name])
            else:
                X = parse_features(rows[name])
                y = parse_labels(rows[name])
                rows[name] = (X, y)
        except Exception:
            print(f"error: cannot read {name}")
            return

    X_train, y_train = rows["train.csv"]
    X_val, y_val = rows["val.csv"]
    X_test, y_test = rows["test.csv"]

    # Standardize with statistics of the unlabeled set.
    mean = X_unl.mean(axis=0)
    std = X_unl.std(axis=0)
    std[std == 0] = 1.0

    def std_t(X):
        return torch.tensor((X - mean) / std, dtype=torch.float32)

    Xu = std_t(X_unl)
    Xtr = std_t(X_train)
    Xva = std_t(X_val)
    Xte = std_t(X_test)
    ytr = torch.tensor(y_train, dtype=torch.long)
    yva = torch.tensor(y_val, dtype=torch.long)
    yte = torch.tensor(y_test, dtype=torch.long)

    torch.manual_seed(0)

    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    mse = nn.MSELoss()

    # Pretraining: autoencoder reconstruction on the unlabeled data.
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)
    n_unl = Xu.shape[0]
    for _ in range(15):
        perm = torch.randperm(n_unl)
        for i in range(0, n_unl, 100):
            xb = Xu[perm[i:i + 100]]
            loss = mse(decoder(encoder(xb)), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(decoder(encoder(Xu)), Xu).item()
    print(f"recon={recon:.6f}")

    # Freeze the encoder.
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        Etr = encoder(Xtr)
        Eva = encoder(Xva)
        Ete = encoder(Xte)

    # Classifier head on frozen embeddings.
    head = nn.Linear(8, 4)
    opt_h = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    best_val = -1.0
    best_epoch = 0
    best_test = 0.0
    since_best = 0
    n_tr = Etr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, 20):
            idx = perm[i:i + 20]
            loss = ce(head(Etr[idx]), ytr[idx])
            opt_h.zero_grad()
            loss.backward()
            opt_h.step()

        with torch.no_grad():
            val_acc = (head(Eva).argmax(dim=1) == yva).float().mean().item()
            test_acc = (head(Ete).argmax(dim=1) == yte).float().mean().item()

        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_test = test_acc
            since_best = 0
        else:
            since_best += 1
            if since_best >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val:.4f}")
    print(f"test_acc={best_test:.4f}")


if __name__ == "__main__":
    main()
