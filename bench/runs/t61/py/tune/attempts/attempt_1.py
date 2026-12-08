import csv
import random

import torch
import torch.nn as nn

LRS = [0.03, 0.003]
MAX_EPOCHS = 40
BATCH = 32


def read_csv(path):
    xs, ys = [], []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            xs.append([float(v) for v in row[:10]])
            ys.append(int(float(row[10])))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def standardize(x, mean, std):
    return (x - mean) / std


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    model.train()
    return (pred == y).float().mean().item()


def train_epochs(x, y, lr, epochs, seed, eval_hook=None):
    """Train for `epochs` epochs; call eval_hook(epoch, model) after each epoch."""
    torch.manual_seed(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    n = x.shape[0]
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, BATCH):
            idx = perm[start:start + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
        if eval_hook is not None:
            eval_hook(epoch, model)
    return model


def main():
    x_train, y_train = read_csv("train.csv")
    x_test, y_test = read_csv("test.csv")

    # Standardize with statistics from the training data only.
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    x_train = standardize(x_train, mean, std)
    x_test = standardize(x_test, mean, std)

    # Hold out 20% of the training rows as validation for choosing settings,
    # so the test set is not used for model selection.
    rng = random.Random(0)
    order = list(range(x_train.shape[0]))
    rng.shuffle(order)
    n_val = x_train.shape[0] // 5
    val_idx = torch.tensor(order[:n_val], dtype=torch.long)
    fit_idx = torch.tensor(order[n_val:], dtype=torch.long)
    x_fit, y_fit = x_train[fit_idx], y_train[fit_idx]
    x_val, y_val = x_train[val_idx], y_train[val_idx]

    best_lr, best_epochs, best_val = None, None, -1.0
    for lr in LRS:
        history = []

        def hook(epoch, model, history=history):
            history.append(accuracy(model, x_val, y_val))

        train_epochs(x_fit, y_fit, lr, MAX_EPOCHS, seed=0, eval_hook=hook)
        for epoch, acc in enumerate(history, start=1):
            if acc > best_val:
                best_val = acc
                best_lr = lr
                best_epochs = epoch

    # Retrain on all training rows with the chosen settings and evaluate on test.
    final = train_epochs(x_train, y_train, best_lr, best_epochs, seed=0)
    test_acc = accuracy(final, x_test, y_test)

    print(f"lr={best_lr}")
    print(f"epochs={best_epochs}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
