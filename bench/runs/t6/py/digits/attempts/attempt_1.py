import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    x = data[:, :64].reshape(-1, 1, 8, 8)
    y = data[:, 64].astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    x_train, y_train = load("train.csv")
    x_test, y_test = load("test.csv")

    model = nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 2 * 2, 4),
    )
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    n = x_train.shape[0]
    batch = 64
    for epoch in range(15):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            if idx.numel() < 2:
                continue
            opt.zero_grad()
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(x_test).argmax(dim=1)
    acc = (pred == y_test).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
