import numpy as np
import torch
import torch.nn as nn


def read_csv(name):
    # Each file has one header line, then numeric rows.
    return np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)


def main():
    names = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]
    data = {}
    for name in names:
        try:
            data[name] = read_csv(name)
        except Exception:
            print(f"error: cannot read {name}")
            return

    torch.manual_seed(0)
    np.random.seed(0)

    unlabeled = data["unlabeled.csv"]
    x_unl = unlabeled
    mean = x_unl.mean(axis=0)
    std = x_unl.std(axis=0)
    std = np.where(std == 0, 1.0, std)

    def standardize(arr):
        return torch.tensor((arr - mean) / std, dtype=torch.float32)

    X_unl = standardize(x_unl)

    tr = data["train.csv"]
    va = data["val.csv"]
    te = data["test.csv"]
    X_tr = standardize(tr[:, :20])
    y_tr = torch.tensor(tr[:, 20].astype(np.int64))
    X_va = standardize(va[:, :20])
    y_va = torch.tensor(va[:, 20].astype(np.int64))
    X_te = standardize(te[:, :20])
    y_te = torch.tensor(te[:, 20].astype(np.int64))

    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))

    # Pretraining: autoencoder reconstruction on the unlabeled data.
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=0.005)
    loss_fn = nn.MSELoss()
    n_unl = X_unl.shape[0]
    for epoch in range(15):
        perm = torch.randperm(n_unl)
        for i in range(0, n_unl, 100):
            idx = perm[i:i + 100]
            batch = X_unl[idx]
            opt.zero_grad()
            loss = loss_fn(decoder(encoder(batch)), batch)
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = loss_fn(decoder(encoder(X_unl)), X_unl).item()
    print(f"recon={recon:.6f}")

    # Classifier: frozen encoder, train only the head on train.csv.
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

    def accuracy(Z, y):
        with torch.no_grad():
            pred = head(Z).argmax(dim=1)
            return (pred == y).float().mean().item()

    best_val = -1.0
    best_epoch = 0
    best_test = 0.0
    bad = 0
    n_tr = Z_tr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, 20):
            idx = perm[i:i + 20]
            head_opt.zero_grad()
            loss = ce(head(Z_tr[idx]), y_tr[idx])
            loss.backward()
            head_opt.step()

        val_acc = accuracy(Z_va, y_va)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_test = accuracy(Z_te, y_te)
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val:.4f}")
    print(f"test_acc={best_test:.4f}")


if __name__ == "__main__":
    main()
