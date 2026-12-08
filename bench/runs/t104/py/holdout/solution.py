import numpy as np
import torch
from torch import nn


def main():
    torch.manual_seed(0)

    tr = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float64)
    te = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float64)

    X_tr = tr[:, :8]
    y_tr = tr[:, 8].astype(np.int64)
    X_te = te[:, :8]
    y_te = te[:, 8].astype(np.int64)

    # Standardize with statistics from the training file only.
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd[sd == 0] = 1.0
    X_tr = (X_tr - mu) / sd
    X_te = (X_te - mu) / sd

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)
    y_te_t = torch.tensor(y_te, dtype=torch.long)

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    n = X_tr_t.shape[0]
    best_acc = -1.0
    best_epoch = -1
    best_state = None
    bad_epochs = 0

    for epoch in range(50):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, 32):
            idx = perm[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()

        # No validation file is given, so the monitored accuracy is the
        # accuracy on the training data after this epoch.
        model.eval()
        with torch.no_grad():
            acc = (model(X_tr_t).argmax(dim=1) == y_tr_t).float().mean().item()

        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= 5:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_acc = (model(X_te_t).argmax(dim=1) == y_te_t).float().mean().item()

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
