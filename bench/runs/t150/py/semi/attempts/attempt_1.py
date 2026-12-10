import copy
import csv

import torch
import torch.nn as nn


def load(name):
    try:
        with open(name, newline="") as f:
            reader = csv.reader(f)
            next(reader)
            rows = [[float(v) for v in row] for row in reader if row]
        return torch.tensor(rows, dtype=torch.float32)
    except (OSError, ValueError, StopIteration):
        return None


def main():
    files = {}
    for name in ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]:
        t = load(name)
        if t is None:
            print(f"error: cannot read {name}")
            return
        files[name] = t

    U = files["unlabeled.csv"]
    mean = U.mean(dim=0)
    std = U.std(dim=0)
    Xu = (U - mean) / std

    tr = files["train.csv"]
    Xtr = (tr[:, :20] - mean) / std
    ytr = tr[:, 20].long()
    va = files["val.csv"]
    Xva = (va[:, :20] - mean) / std
    yva = va[:, 20].long()
    te = files["test.csv"]
    Xte = (te[:, :20] - mean) / std
    yte = te[:, 20].long()

    # Autoencoder pretraining on the unlabeled data.
    torch.manual_seed(0)
    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)
    mse = nn.MSELoss()

    n = Xu.shape[0]
    for epoch in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            idx = perm[i:i + 100]
            opt.zero_grad()
            loss = mse(decoder(encoder(Xu[idx])), Xu[idx])
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(decoder(encoder(Xu)), Xu).item()
    print(f"recon={recon}")

    # Freeze the encoder and precompute its features.
    for p in encoder.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        Ftr = encoder(Xtr)
        Fva = encoder(Xva)
        Fte = encoder(Xte)

    torch.manual_seed(1)
    head = nn.Linear(8, 4)
    head_opt = torch.optim.Adam(head.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    best_val = -1.0
    best_epoch = -1
    best_state = None
    stale = 0
    m = Ftr.shape[0]
    for epoch in range(60):
        perm = torch.randperm(m)
        for i in range(0, m, 20):
            idx = perm[i:i + 20]
            head_opt.zero_grad()
            loss = loss_fn(head(Ftr[idx]), ytr[idx])
            loss.backward()
            head_opt.step()
        with torch.no_grad():
            val_acc = (head(Fva).argmax(dim=1) == yva).float().mean().item()
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(head.state_dict())
            stale = 0
        else:
            stale += 1
            if stale == 5:
                break

    head.load_state_dict(best_state)
    with torch.no_grad():
        test_acc = (head(Fte).argmax(dim=1) == yte).float().mean().item()
    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
