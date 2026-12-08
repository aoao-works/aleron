import numpy as np
import torch
import torch.nn as nn


def main():
    train_np = np.loadtxt("train.csv", delimiter=",", skiprows=1)
    test_np = np.loadtxt("test.csv", delimiter=",", skiprows=1)

    p = np.random.default_rng(0).permutation(len(train_np))
    k = 640
    fit_np = train_np[p[:k]]
    val_np = train_np[p[k:]]

    x_train = fit_np[:, 0:8]
    y_train = fit_np[:, 8]
    x_val = val_np[:, 0:8]
    y_val = val_np[:, 8]
    x_test = test_np[:, 0:8]
    y_test = test_np[:, 8]

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    xtr = torch.tensor(x_train, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.long)
    xva = torch.tensor(x_val, dtype=torch.float32)
    yva = torch.tensor(y_val, dtype=torch.long)
    xte = torch.tensor(x_test, dtype=torch.float32)
    yte = torch.tensor(y_test, dtype=torch.long)

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    n = xtr.shape[0]
    best_acc = -1.0
    best_epoch = -1
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    bad = 0
    for epoch in range(50):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, 32):
            idx = perm[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(xva).argmax(dim=1)
            acc = (pred == yva).float().mean().item()
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(xte).argmax(dim=1)
        test_acc = (pred == yte).float().mean().item()
    print("best_epoch=" + str(best_epoch))
    print("test_acc=" + str(test_acc))


main()
