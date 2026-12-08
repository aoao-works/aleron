import numpy as np
import torch
import torch.nn as nn


def load(name, has_label):
    try:
        arr = np.loadtxt(name, delimiter=",", skiprows=1, ndmin=2, dtype=np.float64)
        expected = 21 if has_label else 20
        if arr.shape[0] == 0 or arr.shape[1] != expected:
            raise ValueError("unexpected shape %s" % (arr.shape,))
    except Exception as e:
        print("error: cannot read %s (%s)" % (name, e))
        return None
    if has_label:
        return arr[:, :20], arr[:, 20].astype(np.int64)
    return arr


def main():
    torch.manual_seed(0)
    np.random.seed(0)

    unl = load("unlabeled.csv", False)
    if unl is None:
        return
    sets = {}
    for name in ("train.csv", "val.csv", "test.csv"):
        r = load(name, True)
        if r is None:
            return
        sets[name] = r

    mean = unl.mean(axis=0)
    std = unl.std(axis=0)
    std[std == 0] = 1.0

    def prep(x):
        return torch.tensor((x - mean) / std, dtype=torch.float32)

    xu = prep(unl)
    xtr, ytr = prep(sets["train.csv"][0]), torch.tensor(sets["train.csv"][1])
    xva, yva = prep(sets["val.csv"][0]), torch.tensor(sets["val.csv"][1])
    xte, yte = prep(sets["test.csv"][0]), torch.tensor(sets["test.csv"][1])

    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))

    # Pretraining
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)
    mse = nn.MSELoss()
    n = xu.shape[0]
    for _ in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            xb = xu[perm[i:i + 100]]
            opt.zero_grad()
            loss = mse(decoder(encoder(xb)), xb)
            loss.backward()
            opt.step()
    with torch.no_grad():
        recon = mse(decoder(encoder(xu)), xu).item()
    print("recon=%.6f" % recon)

    # Freeze encoder
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder.eval()
    with torch.no_grad():
        ftr = encoder(xtr)
        fva = encoder(xva)
        fte = encoder(xte)

    head = nn.Linear(8, 4)
    hopt = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    def acc(f, y):
        with torch.no_grad():
            return (head(f).argmax(dim=1) == y).float().mean().item()

    best_acc = -1.0
    best_epoch = 0
    best_test = 0.0
    since = 0
    m = ftr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(m)
        for i in range(0, m, 20):
            idx = perm[i:i + 20]
            hopt.zero_grad()
            loss = ce(head(ftr[idx]), ytr[idx])
            loss.backward()
            hopt.step()
        va = acc(fva, yva)
        if va > best_acc:
            best_acc = va
            best_epoch = epoch
            best_test = acc(fte, yte)
            since = 0
        else:
            since += 1
            if since >= 5:
                break

    print("best_epoch=%d" % best_epoch)
    print("best_val_acc=%.4f" % best_acc)
    print("test_acc=%.4f" % best_test)


if __name__ == "__main__":
    main()
