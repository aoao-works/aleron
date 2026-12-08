import csv

import torch
import torch.nn as nn

LEARNING_RATES = (0.03, 0.003)
MAX_EPOCHS = 40
BATCH_SIZE = 32
SEED = 0
VAL_SIZE = 120


def read_csv(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [[float(x) for x in row] for row in reader if row]
    data = torch.tensor(rows, dtype=torch.float32)
    return data[:, :10], data[:, 10].long()


def make_model():
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(dim=1) == y).float().mean().item()


def train(lr, X, y, epochs, on_epoch=None):
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(SEED)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(X.shape[0], generator=gen)
        for start in range(0, X.shape[0], BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            optimizer.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            optimizer.step()
        if on_epoch is not None:
            on_epoch(epoch, model)
    return model


def main():
    X_train, y_train = read_csv("train.csv")
    X_test, y_test = read_csv("test.csv")

    # Standardize with statistics from the training data only.
    mean = X_train.mean(dim=0)
    std = X_train.std(dim=0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    # Hold out a validation split of the training data for choosing settings.
    gen = torch.Generator().manual_seed(1)
    perm = torch.randperm(X_train.shape[0], generator=gen)
    val_idx = perm[-VAL_SIZE:]
    fit_idx = perm[:-VAL_SIZE]
    X_fit, y_fit = X_train[fit_idx], y_train[fit_idx]
    X_val, y_val = X_train[val_idx], y_train[val_idx]

    # Sweep learning rates and epochs; pick the best validation accuracy.
    # Ties go to the earlier candidate (lower lr listed first, fewer epochs).
    results = []
    for lr in LEARNING_RATES:
        def record(epoch, model, lr=lr):
            results.append((accuracy(model, X_val, y_val), lr, epoch))
        train(lr, X_fit, y_fit, MAX_EPOCHS, on_epoch=record)

    best_acc, best_lr, best_epochs = results[0]
    for acc, lr, epoch in results[1:]:
        if acc > best_acc:
            best_acc, best_lr, best_epochs = acc, lr, epoch

    # Train on all training data with the chosen settings and evaluate on test.
    model = train(best_lr, X_train, y_train, best_epochs)
    test_acc = accuracy(model, X_test, y_test)

    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
