import numpy as np
import torch
from torch import nn


def load_csv(name):
    """Return the numeric body of a CSV file (header skipped), or None if unreadable."""
    try:
        return np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    except Exception:
        return None


def main():
    torch.manual_seed(0)
    np.random.seed(0)

    names = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]
    raw = {}
    for name in names:
        arr = load_csv(name)
        if arr is None:
            print(f"error: cannot read {name}")
            return
        raw[name] = arr

    unlabeled = raw["unlabeled.csv"]
    mean = unlabeled.mean(axis=0)
    std = unlabeled.std(axis=0)
    std[std == 0] = 1.0

    def to_tensors(arr, with_label):
        feats = (arr[:, :20] - mean) / std
        x = torch.tensor(feats, dtype=torch.float32)
        if with_label:
            y = torch.tensor(arr[:, 20].astype(np.int64), dtype=torch.long)
            return x, y
        return x

    x_unl = to_tensors(unlabeled, False)
    x_train, y_train = to_tensors(raw["train.csv"], True)
    x_val, y_val = to_tensors(raw["val.csv"], True)
    x_test, y_test = to_tensors(raw["test.csv"], True)

    # Autoencoder pretraining on the unlabeled data.
    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    mse = nn.MSELoss()
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)

    n_unl = x_unl.shape[0]
    for _ in range(15):
        perm = torch.randperm(n_unl)
        for start in range(0, n_unl, 100):
            idx = perm[start:start + 100]
            xb = x_unl[idx]
            opt.zero_grad()
            loss = mse(decoder(encoder(xb)), xb)
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse(decoder(encoder(x_unl)), x_unl).item()
    print(f"recon={recon:.6f}")

    # Freeze the encoder and precompute its codes.
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder.eval()
    with torch.no_grad():
        z_train = encoder(x_train)
        z_val = encoder(x_val)
        z_test = encoder(x_test)

    head = nn.Linear(8, 4)
    head_opt = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    def accuracy(z, y):
        with torch.no_grad():
            pred = head(z).argmax(dim=1)
            return (pred == y).float().mean().item()

    n_train = z_train.shape[0]
    best_val = -1.0
    best_epoch = 0
    best_test = 0.0
    bad_epochs = 0
    for epoch in range(1, 61):
        perm = torch.randperm(n_train)
        for start in range(0, n_train, 20):
            idx = perm[start:start + 20]
            head_opt.zero_grad()
            loss = ce(head(z_train[idx]), y_train[idx])
            loss.backward()
            head_opt.step()

        val_acc = accuracy(z_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_test = accuracy(z_test, y_test)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val:.6f}")
    print(f"test_acc={best_test:.6f}")


if __name__ == "__main__":
    main()
