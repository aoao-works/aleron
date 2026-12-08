import numpy as np
import torch
import torch.nn as nn

LRS = [0.03, 0.003]
MAX_EPOCHS = 40
BATCH = 32
SEED = 0


def load(path):
    arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    X = arr[:, :-1]
    y = arr[:, -1].astype(np.int64)
    return X, y


def standardize(fit_X, *others):
    mu = fit_X.mean(axis=0)
    sd = fit_X.std(axis=0)
    sd[sd == 0] = 1.0
    out = [(fit_X - mu) / sd]
    for X in others:
        out.append((X - mu) / sd)
    return out


def to_t(X, y=None):
    Xt = torch.tensor(X, dtype=torch.float32)
    if y is None:
        return Xt
    return Xt, torch.tensor(y, dtype=torch.long)


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).float().mean().item()


def train_curve(Xtr, ytr, lr, epochs, Xev, yev):
    """Train from a fixed seed; return accuracy on the eval set after each epoch."""
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator()
    gen.manual_seed(SEED)
    n = Xtr.shape[0]
    curve = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        curve.append(accuracy(model, Xev, yev))
    return model, curve


def main():
    X_train, y_train = load("train.csv")
    X_test, y_test = load("test.csv")

    # Hold out 20% of train for choosing lr and epochs (test is not used for selection).
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(X_train.shape[0])
    n_val = X_train.shape[0] // 5
    val_idx = perm[:n_val]
    fit_idx = perm[n_val:]

    Xfit_raw, Xval_raw = X_train[fit_idx], X_train[val_idx]
    yfit, yval = y_train[fit_idx], y_train[val_idx]
    Xfit, Xval = standardize(Xfit_raw, Xval_raw)
    Xfit_t, yfit_t = to_t(Xfit, yfit)
    Xval_t, yval_t = to_t(Xval, yval)

    best_acc = -1.0
    best_lr = None
    best_epochs = None
    for lr in LRS:
        _, curve = train_curve(Xfit_t, yfit_t, lr, MAX_EPOCHS, Xval_t, yval_t)
        for ep, acc in enumerate(curve, start=1):
            # strict > keeps the first (lower lr, then fewer epochs) on ties
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_epochs = ep

    # Retrain on all of train with the chosen settings and evaluate on test.
    X_all, X_test_s = standardize(X_train, X_test)
    Xall_t, yall_t = to_t(X_all, y_train)
    Xtest_t, ytest_t = to_t(X_test_s, y_test)
    model, _ = train_curve(Xall_t, yall_t, best_lr, best_epochs, Xtest_t, ytest_t)
    test_acc = accuracy(model, Xtest_t, ytest_t)

    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
