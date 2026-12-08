import csv

import torch
import torch.nn as nn


def read_csv(name):
    with open(name, newline="") as f:
        rows = list(csv.reader(f))
    data = [[float(v) for v in r] for r in rows[1:] if r]
    return torch.tensor(data, dtype=torch.float32)


def main():
    names = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]
    data = {}
    for name in names:
        try:
            data[name] = read_csv(name)
        except Exception:
            print(f"error: cannot read {name}")
            return

    unl = data["unlabeled.csv"][:, :20]
    mean = unl.mean(dim=0)
    std = unl.std(dim=0)
    std = torch.where(std == 0, torch.ones_like(std), std)

    def split(t):
        x = (t[:, :20] - mean) / std
        y = t[:, 20].round().long()
        return x, y

    Xu = (unl - mean) / std
    Xtr, ytr = split(data["train.csv"])
    Xva, yva = split(data["val.csv"])
    Xte, yte = split(data["test.csv"])

    torch.manual_seed(0)

    enc = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    mse = nn.MSELoss()
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.005)

    n = Xu.shape[0]
    for _ in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            xb = Xu[perm[i:i + 100]]
            opt.zero_grad()
            loss = mse(dec(enc(xb)), xb)
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(dec(enc(Xu)), Xu).item()
    print(f"recon={recon:.6f}")

    # Freeze the encoder: no gradients, fixed features.
    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        Ftr = enc(Xtr)
        Fva = enc(Xva)
        Fte = enc(Xte)

    head = nn.Linear(8, 4)
    head_opt = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    ntr = Ftr.shape[0]
    best_acc = -1.0
    best_epoch = 0
    best_test_acc = 0.0
    wait = 0
    for epoch in range(1, 61):
        perm = torch.randperm(ntr)
        for i in range(0, ntr, 20):
            idx = perm[i:i + 20]
            head_opt.zero_grad()
            loss = ce(head(Ftr[idx]), ytr[idx])
            loss.backward()
            head_opt.step()

        with torch.no_grad():
            val_acc = (head(Fva).argmax(dim=1) == yva).float().mean().item()
            test_acc = (head(Fte).argmax(dim=1) == yte).float().mean().item()

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_test_acc = test_acc
            wait = 0
        else:
            wait += 1
            if wait >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_acc:.4f}")
    print(f"test_acc={best_test_acc:.4f}")


if __name__ == "__main__":
    main()
