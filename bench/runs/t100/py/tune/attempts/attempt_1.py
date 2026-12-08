import numpy as np
import torch
from torch import nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    X = data[:, :10].astype(np.float32)
    y = data[:, 10].astype(np.int64)
    return X, y


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    model.train()
    return (pred == y).float().mean().item()


def train_curve(Xtr, ytr, lr, epochs, Xev, yev, seed=0):
    # Trains for `epochs` epochs and returns the evaluation accuracy after each epoch.
    torch.manual_seed(seed)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    n = Xtr.shape[0]
    accs = []
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        accs.append(accuracy(model, Xev, yev))
    return accs


def main():
    Xtr_all, ytr_all = load("train.csv")
    Xte, yte = load("test.csv")

    # Standardize with training-set statistics.
    mean = Xtr_all.mean(axis=0)
    std = Xtr_all.std(axis=0)
    std[std == 0] = 1.0
    Xtr_all = (Xtr_all - mean) / std
    Xte = (Xte - mean) / std

    # Hold out a validation split of the training data for choosing lr and epochs.
    rng = np.random.default_rng(0)
    perm = rng.permutation(Xtr_all.shape[0])
    n_val = Xtr_all.shape[0] // 5
    val_idx, fit_idx = perm[:n_val], perm[n_val:]

    Xfit = torch.from_numpy(Xtr_all[fit_idx])
    yfit = torch.from_numpy(ytr_all[fit_idx])
    Xval = torch.from_numpy(Xtr_all[val_idx])
    yval = torch.from_numpy(ytr_all[val_idx])

    best_acc, best_lr, best_epochs = -1.0, None, None
    for lr in [0.03, 0.003]:
        accs = train_curve(Xfit, yfit, lr, 40, Xval, yval)
        for epochs in range(1, 41):
            acc = accs[epochs - 1]
            if acc > best_acc:
                best_acc, best_lr, best_epochs = acc, lr, epochs

    # Retrain on all training data with the chosen settings and evaluate on test.
    Xfull = torch.from_numpy(Xtr_all)
    yfull = torch.from_numpy(ytr_all)
    Xtest = torch.from_numpy(Xte)
    ytest = torch.from_numpy(yte)
    test_accs = train_curve(Xfull, yfull, best_lr, best_epochs, Xtest, ytest)
    test_acc = test_accs[-1]

    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
