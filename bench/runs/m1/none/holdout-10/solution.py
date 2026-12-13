import copy
import csv
import os

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    with open(os.path.join(HERE, name), newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        rows = [r for r in reader if r]
    x = torch.tensor([[float(v) for v in r[:8]] for r in rows], dtype=torch.float32)
    y = torch.tensor([int(float(r[8])) for r in rows], dtype=torch.long)
    return x, y


def main():
    torch.manual_seed(0)

    x_train, y_train = load("train.csv")
    x_test, y_test = load("test.csv")

    # Standardize using training statistics only.
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    def accuracy(x, y):
        model.eval()
        with torch.no_grad():
            pred = model(x).argmax(dim=1)
        model.train()
        return (pred == y).float().mean().item()

    # No validation file is given, so the monitored accuracy is the
    # accuracy on the training data, evaluated after each epoch.
    best_acc = -1.0
    best_epoch = -1
    best_state = None
    epochs_since_best = 0
    n = x_train.shape[0]
    batch_size = 32

    for epoch in range(50):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()

        acc = accuracy(x_train, y_train)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_since_best = 0
        else:
            epochs_since_best += 1
            if epochs_since_best >= 5:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(x_test, y_test)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
