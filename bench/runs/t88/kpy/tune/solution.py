import numpy as np
import torch


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    x = torch.tensor(data[:, 0:10], dtype=torch.float32)
    y = torch.tensor(data[:, 10], dtype=torch.long)
    return x, y


def make_model():
    return torch.nn.Sequential(
        torch.nn.Linear(10, 128),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 3),
    )


def accuracy(model, x, y):
    with torch.no_grad():
        return ((model(x).argmax(dim=1) == y).float().mean()).item()


def train_epoch(model, opt, x, y, perm):
    n = x.shape[0]
    for start in range(0, n, 32):
        idx = perm[start:start + 32]
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x[idx]), y[idx])
        loss.backward()
        opt.step()


def train(x, y, lr, epochs):
    torch.manual_seed(0)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = x.shape[0]
    for epoch in range(epochs):
        perm = torch.randperm(n)
        train_epoch(model, opt, x, y, perm)
    return model


def main():
    x_all, y_all = load("train.csv")
    x_test, y_test = load("test.csv")

    gen = torch.Generator()
    gen.manual_seed(0)
    order = torch.randperm(x_all.shape[0], generator=gen)
    n_fit = 480
    fit_idx = order[:n_fit]
    val_idx = order[n_fit:]
    x_fit = x_all[fit_idx]
    y_fit = y_all[fit_idx]
    x_val = x_all[val_idx]
    y_val = y_all[val_idx]

    mean = x_fit.mean(dim=0)
    std = x_fit.std(dim=0)
    x_fit = (x_fit - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    best_acc = -1.0
    best_lr = 0.0
    best_epochs = 0
    for lr in [0.03, 0.003]:
        torch.manual_seed(0)
        model = make_model()
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for epoch in range(1, 41):
            perm = torch.randperm(n_fit)
            train_epoch(model, opt, x_fit, y_fit, perm)
            acc = accuracy(model, x_val, y_val)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_epochs = epoch

    final = train(x_fit, y_fit, best_lr, best_epochs)
    test_acc = accuracy(final, x_test, y_test)

    print("lr=" + str(best_lr))
    print("epochs=" + str(best_epochs))
    print("test_acc=" + str(test_acc))


main()
