import csv
import sys

import torch
from torch import nn

FEATURES = 20


def load(name, labeled):
    try:
        with open(name, newline="") as f:
            reader = csv.reader(f)
            next(reader)
            rows = [r for r in reader if r]
    except OSError:
        print(f"error: cannot read {name}")
        sys.exit(0)
    x = torch.tensor([[float(v) for v in r[:FEATURES]] for r in rows], dtype=torch.float32)
    if not labeled:
        return x, None
    y = torch.tensor([int(float(r[FEATURES])) for r in rows], dtype=torch.long)
    return x, y


def main():
    torch.manual_seed(0)

    u, _ = load("unlabeled.csv", labeled=False)
    x_train, y_train = load("train.csv", labeled=True)
    x_val, y_val = load("val.csv", labeled=True)
    x_test, y_test = load("test.csv", labeled=True)

    # Standardize every set with the statistics of the unlabeled data.
    mean = u.mean(dim=0)
    std = u.std(dim=0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    u = (u - mean) / std
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    # Autoencoder pretraining.
    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)
    mse = nn.MSELoss()
    n = u.shape[0]
    for _ in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            xb = u[perm[i:i + 100]]
            opt.zero_grad()
            loss = mse(decoder(encoder(xb)), xb)
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(decoder(encoder(u)), u).item()
    print(f"recon={recon:.6f}")

    # Frozen encoder: its output is computed once and never changes.
    with torch.no_grad():
        z_train = encoder(x_train)
        z_val = encoder(x_val)
        z_test = encoder(x_test)

    # Classifier head on top of the frozen encoder.
    head = nn.Linear(8, 4)
    head_opt = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_epoch = 0
    best_test_acc = 0.0
    wait = 0
    m = z_train.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(m)
        for i in range(0, m, 20):
            idx = perm[i:i + 20]
            head_opt.zero_grad()
            loss = ce(head(z_train[idx]), y_train[idx])
            loss.backward()
            head_opt.step()

        with torch.no_grad():
            val_acc = (head(z_val).argmax(dim=1) == y_val).float().mean().item()
            test_acc = (head(z_test).argmax(dim=1) == y_test).float().mean().item()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_test_acc = test_acc
            wait = 0
        else:
            wait += 1
            if wait >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val_acc:.4f}")
    print(f"test_acc={best_test_acc:.4f}")


if __name__ == "__main__":
    main()
