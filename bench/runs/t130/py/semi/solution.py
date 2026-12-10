import csv

import torch
import torch.nn as nn


def read_csv(path, has_label):
    """Return (features, labels or None). Raises OSError if unreadable."""
    xs, ys = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            if has_label:
                xs.append([float(v) for v in row[:-1]])
                ys.append(int(float(row[-1])))
            else:
                xs.append([float(v) for v in row])
    X = torch.tensor(xs, dtype=torch.float32)
    y = torch.tensor(ys, dtype=torch.long) if has_label else None
    return X, y


def main():
    files = [
        ("unlabeled.csv", False),
        ("train.csv", True),
        ("val.csv", True),
        ("test.csv", True),
    ]
    data = {}
    for name, has_label in files:
        try:
            data[name] = read_csv(name, has_label)
        except (OSError, ValueError, StopIteration):
            print(f"error: cannot read {name}")
            return

    U, _ = data["unlabeled.csv"]
    X_train, y_train = data["train.csv"]
    X_val, y_val = data["val.csv"]
    X_test, y_test = data["test.csv"]

    mean = U.mean(dim=0)
    std = U.std(dim=0)
    U = (U - mean) / std
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    torch.manual_seed(0)
    encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
    decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))

    # Pretraining: reconstruct the unlabeled data
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=0.005)
    mse_fn = nn.MSELoss()
    n = U.shape[0]
    for _ in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 100):
            idx = perm[i:i + 100]
            opt.zero_grad()
            loss = mse_fn(decoder(encoder(U[idx])), U[idx])
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = mse_fn(decoder(encoder(U)), U).item()
    print(f"recon={recon:.6f}")

    # Classifier: frozen encoder, train only the head
    for p in encoder.parameters():
        p.requires_grad_(False)
    head = nn.Linear(8, 4)
    opt2 = torch.optim.Adam(head.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    def predict(X):
        with torch.no_grad():
            return head(encoder(X)).argmax(dim=1)

    def accuracy(X, y):
        return (predict(X) == y).float().mean().item()

    best_val = -1.0
    best_epoch = -1
    best_test = 0.0
    bad_epochs = 0
    m = X_train.shape[0]
    for epoch in range(60):
        perm = torch.randperm(m)
        for i in range(0, m, 20):
            idx = perm[i:i + 20]
            with torch.no_grad():
                h = encoder(X_train[idx])
            opt2.zero_grad()
            loss = loss_fn(head(h), y_train[idx])
            loss.backward()
            opt2.step()

        val_acc = accuracy(X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_test = accuracy(X_test, y_test)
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
