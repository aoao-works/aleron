import numpy as np
import torch
from torch import nn

FILES = ["unlabeled.csv", "train.csv", "val.csv", "test.csv"]


def read_csv(name):
    try:
        data = np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float64)
    except (OSError, ValueError):
        print(f"error: cannot read {name}")
        return None
    return data


def main():
    loaded = {}
    for name in FILES:
        data = read_csv(name)
        if data is None:
            return
        loaded[name] = data

    unlabeled = loaded["unlabeled.csv"]
    mean = unlabeled.mean(axis=0)
    std = unlabeled.std(axis=0)

    def split(data):
        x = (data[:, :20] - mean) / std
        return torch.tensor(x, dtype=torch.float32)

    def split_labels(data):
        return torch.tensor(data[:, 20].astype(np.int64), dtype=torch.long)

    x_unlab = split(unlabeled)
    x_train = split(loaded["train.csv"])
    y_train = split_labels(loaded["train.csv"])
    x_val = split(loaded["val.csv"])
    y_val = split_labels(loaded["val.csv"])
    x_test = split(loaded["test.csv"])
    y_test = split_labels(loaded["test.csv"])

    torch.manual_seed(0)

    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
    ae_params = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.Adam(ae_params, lr=0.005)
    loss_fn = nn.MSELoss()

    n_unlab = x_unlab.shape[0]
    for epoch in range(15):
        perm = torch.randperm(n_unlab)
        for start in range(0, n_unlab, 100):
            idx = perm[start:start + 100]
            batch = x_unlab[idx]
            optimizer.zero_grad()
            loss = loss_fn(decoder(encoder(batch)), batch)
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        recon = loss_fn(decoder(encoder(x_unlab)), x_unlab).item()
    print(f"recon={recon:.6f}")

    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder.eval()

    head = nn.Linear(8, 4)
    head_opt = torch.optim.Adam(head.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()

    def accuracy(x, y):
        with torch.no_grad():
            pred = head(encoder(x)).argmax(dim=1)
            return (pred == y).float().mean().item()

    best_val = -1.0
    best_epoch = 0
    best_test = 0.0
    bad = 0
    n_train = x_train.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(n_train)
        for start in range(0, n_train, 20):
            idx = perm[start:start + 20]
            with torch.no_grad():
                feats = encoder(x_train[idx])
            head_opt.zero_grad()
            loss = ce(head(feats), y_train[idx])
            loss.backward()
            head_opt.step()

        val_acc = accuracy(x_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_test = accuracy(x_test, y_test)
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
