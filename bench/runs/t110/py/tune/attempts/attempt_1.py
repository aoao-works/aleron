import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    X = data[:, :10]
    y = data[:, 10].astype(np.int64)
    return X, y


def standardize(X_ref, *others):
    mean = X_ref.mean(axis=0)
    std = X_ref.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    out = [(X_ref - mean) / std]
    for X in others:
        out.append((X - mean) / std)
    return out


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    model.train()
    return (pred == y).float().mean().item()


def train_run(X_tr, y_tr, lr, max_epochs, X_eval=None, y_eval=None):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(1)
    n = X_tr.shape[0]
    history = []
    for epoch in range(1, max_epochs + 1):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        if X_eval is not None:
            history.append(accuracy(model, X_eval, y_eval))
    return model, history


def main():
    X_train, y_train = load("train.csv")
    X_test, y_test = load("test.csv")

    # Hold out a validation split from train for choosing lr and epochs,
    # so the test set is only used for the final report.
    rng = np.random.RandomState(42)
    order = rng.permutation(X_train.shape[0])
    n_val = 150
    val_idx = order[:n_val]
    fit_idx = order[n_val:]

    Xf_raw, yf = X_train[fit_idx], y_train[fit_idx]
    Xv_raw, yv = X_train[val_idx], y_train[val_idx]
    Xf, Xv = standardize(Xf_raw, Xv_raw)
    Xf_t = torch.tensor(Xf, dtype=torch.float32)
    Xv_t = torch.tensor(Xv, dtype=torch.float32)
    yf_t = torch.tensor(yf, dtype=torch.long)
    yv_t = torch.tensor(yv, dtype=torch.long)

    max_epochs = 40
    best_acc = -1.0
    best_lr = None
    best_epochs = None
    for lr in [0.03, 0.003]:
        _, history = train_run(Xf_t, yf_t, lr, max_epochs, Xv_t, yv_t)
        for epochs in range(1, max_epochs + 1):
            acc = history[epochs - 1]
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_epochs = epochs

    # Retrain on the full training set with the chosen settings.
    X_full, X_te = standardize(X_train, X_test)
    X_full_t = torch.tensor(X_full, dtype=torch.float32)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)
    y_full_t = torch.tensor(y_train, dtype=torch.long)
    y_te_t = torch.tensor(y_test, dtype=torch.long)
    model, _ = train_run(X_full_t, y_full_t, best_lr, best_epochs)
    test_acc = accuracy(model, X_te_t, y_te_t)

    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={test_acc:.6f}")


if __name__ == "__main__":
    main()
