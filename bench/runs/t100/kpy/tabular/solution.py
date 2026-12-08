import numpy as np
import torch
import torch.nn as nn


def main():
    train = np.loadtxt("train.csv", delimiter=",", skiprows=1, ndmin=2)
    test = np.loadtxt("test.csv", delimiter=",", skiprows=1, ndmin=2)

    X_train = torch.tensor(train[:, 0:8], dtype=torch.float32)
    y_train = torch.tensor(train[:, 8], dtype=torch.long)
    X_test = torch.tensor(test[:, 0:8], dtype=torch.float32)
    y_test = torch.tensor(test[:, 8], dtype=torch.long)

    mean = X_train.mean(dim=0)
    std = X_train.std(dim=0)
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    model = nn.Sequential(
        nn.Linear(8, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    n = X_train.shape[0]
    batch_size = 32
    for epoch in range(30):
        order = torch.randperm(n)
        batch_losses = []
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            xb = X_train[idx]
            yb = y_train[idx]
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        mean_loss = sum(batch_losses) / len(batch_losses)
        print(f"epoch={epoch} loss={mean_loss}")

    with torch.no_grad():
        logits = model(X_test)
        pred = logits.argmax(dim=1)
        acc = (pred == y_test).float().mean().item()
    print(f"test_acc={acc}")


main()
