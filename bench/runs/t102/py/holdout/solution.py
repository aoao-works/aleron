import copy
import csv

import torch
import torch.nn as nn


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header line
        rows = [[float(v) for v in row] for row in reader if row]
    data = torch.tensor(rows, dtype=torch.float32)
    x = data[:, :8]
    y = data[:, 8].round().long()
    return x, y


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(0)

    x_train, y_train = load("train.csv")
    x_test, y_test = load("test.csv")

    # Standardize with training statistics only.
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0)
    std[std == 0] = 1.0
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    model = nn.Sequential(
        nn.Linear(8, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    n = x_train.shape[0]
    batch_size = 32
    max_epochs = 50
    patience = 5

    best_acc = -1.0
    best_epoch = -1
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()

        # Monitored accuracy: accuracy on the training set (no validation file given).
        train_acc = accuracy(model, x_train, y_train)
        if train_acc > best_acc:
            best_acc = train_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, x_test, y_test)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
