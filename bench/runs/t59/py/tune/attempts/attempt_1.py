import csv

import torch
from torch import nn

LRS = [0.03, 0.003]
MAX_EPOCHS = 40
BATCH = 32
SEED = 0


def load(path):
    xs, ys = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row or all(c.strip() == "" for c in row):
                continue
            vals = [float(v) for v in row]
            xs.append(vals[:10])
            ys.append(int(vals[10]))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).sum().item() / len(y)


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def train(X, y, lr, epochs, eval_fn=None):
    """Train for `epochs` epochs; return the model and the per-epoch eval results."""
    torch.manual_seed(SEED)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    n = X.shape[0]
    history = []
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
        if eval_fn is not None:
            history.append(eval_fn(model))
    return model, history


def main():
    Xtr, ytr = load("train.csv")
    Xte, yte = load("test.csv")

    # Standardize with statistics from the training data only.
    mean = Xtr.mean(dim=0)
    std = Xtr.std(dim=0)
    std[std == 0] = 1.0
    Xtr = (Xtr - mean) / std
    Xte = (Xte - mean) / std

    # Select lr and epochs on a validation split carved out of train.csv,
    # so test.csv is not used for choosing settings.
    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(Xtr.shape[0], generator=gen)
    n_val = Xtr.shape[0] // 5
    val_idx, fit_idx = perm[:n_val], perm[n_val:]
    Xfit, yfit = Xtr[fit_idx], ytr[fit_idx]
    Xval, yval = Xtr[val_idx], ytr[val_idx]

    best_lr, best_epochs, best_acc = None, None, -1.0
    for lr in LRS:
        _, hist = train(Xfit, yfit, lr, MAX_EPOCHS,
                        eval_fn=lambda m: accuracy(m, Xval, yval))
        for ep, acc in enumerate(hist, start=1):
            if acc > best_acc:  # strict: ties keep the earlier (fewer epochs, first lr)
                best_lr, best_epochs, best_acc = lr, ep, acc

    # Retrain on all of train.csv with the chosen settings and evaluate on test.csv.
    model, _ = train(Xtr, ytr, best_lr, best_epochs)
    test_acc = accuracy(model, Xte, yte)

    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
