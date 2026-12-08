import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    x = data[:, :8]
    y = data[:, 8].astype(np.int64)
    return x, y


def main():
    torch.manual_seed(0)

    x_train_all, y_train_all = load("train.csv")
    x_test, y_test = load("test.csv")

    # No validation file is given: hold out 20% of train.csv (fixed seed) for early stopping.
    gen = np.random.default_rng(0)
    perm = gen.permutation(len(x_train_all))
    n_val = len(x_train_all) // 5
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    x_tr, y_tr = x_train_all[tr_idx], y_train_all[tr_idx]
    x_val, y_val = x_train_all[val_idx], y_train_all[val_idx]

    # Standardize using statistics of the training portion only.
    mean = x_tr.mean(axis=0)
    std = x_tr.std(axis=0)
    std[std == 0] = 1.0

    def prep(x):
        return torch.tensor((x - mean) / std, dtype=torch.float32)

    xtr = prep(x_tr)
    ytr = torch.tensor(y_tr, dtype=torch.long)
    xval = prep(x_val)
    yval = torch.tensor(y_val, dtype=torch.long)
    xte = prep(x_test)
    yte = torch.tensor(y_test, dtype=torch.long)

    model = nn.Sequential(
        nn.Linear(8, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    def accuracy(x, y):
        model.eval()
        with torch.no_grad():
            pred = model(x).argmax(dim=1)
            return (pred == y).float().mean().item()

    max_epochs = 50
    patience = 5
    best_acc = -1.0
    best_epoch = -1
    best_state = None
    bad_epochs = 0
    batch_size = 32
    n = len(xtr)

    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()

        val_acc = accuracy(xval, yval)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(xte, yte)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
