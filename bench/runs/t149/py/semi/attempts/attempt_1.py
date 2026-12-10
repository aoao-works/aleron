import csv

import torch
import torch.nn as nn


def load_features(name):
    with open(name, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return torch.tensor([[float(v) for v in r] for r in rows[1:]], dtype=torch.float32)


def load_labeled(name):
    data = load_features(name)
    return data[:, :-1], data[:, -1].long()


def main():
    try:
        xun = load_features("unlabeled.csv")
    except (OSError, ValueError):
        print("error: cannot read unlabeled.csv")
        return
    try:
        xtr, ytr = load_labeled("train.csv")
    except (OSError, ValueError):
        print("error: cannot read train.csv")
        return
    try:
        xva, yva = load_labeled("val.csv")
    except (OSError, ValueError):
        print("error: cannot read val.csv")
        return
    try:
        xte, yte = load_labeled("test.csv")
    except (OSError, ValueError):
        print("error: cannot read test.csv")
        return

    mean = xun.mean(0)
    std = xun.std(0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    xun = (xun - mean) / std
    xtr = (xtr - mean) / std
    xva = (xva - mean) / std
    xte = (xte - mean) / std

    torch.manual_seed(0)
    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=0.005)
    mse = nn.MSELoss()

    n = xun.shape[0]
    for epoch in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            idx = perm[i:i + 100]
            opt.zero_grad()
            loss = mse(decoder(encoder(xun[idx])), xun[idx])
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(decoder(encoder(xun)), xun).item()
    print(f"recon={recon}")

    # Freeze the encoder: its outputs are computed once and it is never updated.
    for p in encoder.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        ztr = encoder(xtr)
        zva = encoder(xva)
        zte = encoder(xte)

    torch.manual_seed(0)
    head = nn.Linear(8, 4)
    hopt = torch.optim.Adam(head.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    def accuracy(z, y):
        with torch.no_grad():
            return (head(z).argmax(1) == y).float().mean().item()

    best_val = -1.0
    best_epoch = -1
    best_state = None
    bad = 0
    m = ztr.shape[0]
    for epoch in range(60):
        perm = torch.randperm(m)
        for i in range(0, m, 20):
            idx = perm[i:i + 20]
            hopt.zero_grad()
            loss = loss_fn(head(ztr[idx]), ytr[idx])
            loss.backward()
            hopt.step()
        val = accuracy(zva, yva)
        if val > best_val:
            best_val = val
            best_epoch = epoch
            bad = 0
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break

    head.load_state_dict(best_state)
    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val}")
    print(f"test_acc={accuracy(zte, yte)}")


if __name__ == "__main__":
    main()
