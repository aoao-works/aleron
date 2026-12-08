import numpy as np
import torch
import torch.nn as nn


class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(20, 32),
            nn.ReLU(),
            nn.Linear(32, 8),
        )
        self.dec = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, 20),
        )

    def forward(self, x):
        return self.dec(self.enc(x))

    def encode(self, x):
        return self.enc(x)


def accuracy(head, z, y):
    with torch.no_grad():
        pred = head(z).argmax(dim=1)
        return (pred == y).float().mean().item()


def main():
    torch.manual_seed(0)

    try:
        d_unl = np.loadtxt("unlabeled.csv", delimiter=",", skiprows=1, dtype=np.float32)
    except (OSError, ValueError, IndexError):
        print("error: cannot read unlabeled.csv")
        return
    try:
        d_tr = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
    except (OSError, ValueError, IndexError):
        print("error: cannot read train.csv")
        return
    try:
        d_va = np.loadtxt("val.csv", delimiter=",", skiprows=1, dtype=np.float32)
    except (OSError, ValueError, IndexError):
        print("error: cannot read val.csv")
        return
    try:
        d_te = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)
    except (OSError, ValueError, IndexError):
        print("error: cannot read test.csv")
        return

    x_unl = torch.tensor(d_unl[:, :20])
    x_tr = torch.tensor(d_tr[:, :20])
    x_va = torch.tensor(d_va[:, :20])
    x_te = torch.tensor(d_te[:, :20])
    y_tr = torch.tensor(d_tr[:, 20]).long()
    y_va = torch.tensor(d_va[:, 20]).long()
    y_te = torch.tensor(d_te[:, 20]).long()

    # Standardize with statistics of the unlabeled set only.
    mean = x_unl.mean(dim=0)
    std = x_unl.std(dim=0, unbiased=False)
    std = std + (std == 0).float()
    x_unl = (x_unl - mean) / std
    x_tr = (x_tr - mean) / std
    x_va = (x_va - mean) / std
    x_te = (x_te - mean) / std

    model = AutoEncoder()

    # Pretraining: reconstruct the unlabeled data.
    loss_fn = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    n_unl = x_unl.shape[0]
    for epoch in range(15):
        perm = torch.randperm(n_unl)
        for start in range(0, n_unl, 100):
            idx = perm[start:start + 100]
            batch = x_unl[idx]
            opt.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            opt.step()

    with torch.no_grad():
        recon = loss_fn(model(x_unl), x_unl).item()
    print(f"recon={recon:.6f}")

    # The encoder is no longer updated; precompute its codes.
    with torch.no_grad():
        z_tr = model.encode(x_tr)
        z_va = model.encode(x_va)
        z_te = model.encode(x_te)

    # Classifier head on the frozen codes.
    head = nn.Linear(8, 4)
    cls_opt = torch.optim.Adam(head.parameters(), lr=0.01)
    cls_loss = nn.CrossEntropyLoss()

    best_val = -1.0
    best_epoch = 0
    best_test = 0.0
    bad_epochs = 0
    n_tr = z_tr.shape[0]
    for epoch in range(1, 61):
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, 20):
            idx = perm[start:start + 20]
            cls_opt.zero_grad()
            loss = cls_loss(head(z_tr[idx]), y_tr[idx])
            loss.backward()
            cls_opt.step()

        val_acc = accuracy(head, z_va, y_va)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_test = accuracy(head, z_te, y_te)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= 5:
                break

    print(f"best_epoch={best_epoch}")
    print(f"best_val_acc={best_val:.4f}")
    print(f"test_acc={best_test:.4f}")


if __name__ == "__main__":
    main()
