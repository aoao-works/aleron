import numpy as np
import torch
from torch import nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    x = data[:, 0:8]
    y = data[:, 8].astype(np.int64)
    return x, y


def main():
    torch.manual_seed(0)
    x_train_np, y_train_np = load("train.csv")
    x_test_np, y_test_np = load("test.csv")

    mean = x_train_np.mean(axis=0)
    std = x_train_np.std(axis=0)
    x_train = torch.tensor((x_train_np - mean) / std, dtype=torch.float32)
    x_test = torch.tensor((x_test_np - mean) / std, dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.long)
    y_test = torch.tensor(y_test_np, dtype=torch.long)

    # No validation file is given: hold out 20% of train.csv as the validation
    # rows that early stopping monitors; the model never trains on them.
    p = np.random.default_rng(0).permutation(x_train.shape[0])
    k = int(0.8 * x_train.shape[0])
    tr_idx = torch.tensor(p[:k], dtype=torch.long)
    va_idx = torch.tensor(p[k:], dtype=torch.long)
    x_tr, y_tr = x_train[tr_idx], y_train[tr_idx]
    x_va, y_va = x_train[va_idx], y_train[va_idx]

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    n = x_tr.shape[0]
    best_acc = -1.0
    best_epoch = -1
    best_state = None
    wait = 0

    for epoch in range(50):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, 32):
            idx = perm[start:start + 32]
            optimizer.zero_grad()
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(x_va).argmax(dim=1)
            acc = (pred == y_va).float().mean().item()

        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 5:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_pred = model(x_test).argmax(dim=1)
        test_acc = (test_pred == y_test).float().mean().item()

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
