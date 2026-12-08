import numpy as np
import torch


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    x = data[:, :8]
    y = data[:, 8].astype(np.int64)
    return x, y


def main():
    x_train, y_train = load("train.csv")
    x_test, y_test = load("test.csv")

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    xt = torch.tensor(x_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.long)
    xte = torch.tensor(x_test, dtype=torch.float32)
    yte = torch.tensor(y_test, dtype=torch.long)

    model = torch.nn.Sequential(
        torch.nn.Linear(8, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 3),
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    n = xt.shape[0]
    for epoch in range(30):
        order = torch.randperm(n)
        total = 0.0
        count = 0
        for start in range(0, n, 32):
            idx = order[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item()
            count += 1
        print(f"epoch={epoch} loss={total / count}")

    with torch.no_grad():
        pred = model(xte).argmax(dim=1)
        acc = (pred == yte).float().mean().item()
    print(f"test_acc={acc}")


main()
