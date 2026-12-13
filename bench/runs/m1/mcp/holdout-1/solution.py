import csv
import copy

import torch
import torch.nn as nn

SEED = 0
HOLDOUT_FRAC = 0.2
BATCH_SIZE = 32
MAX_EPOCHS = 50
PATIENCE = 5


def load_csv(path):
    feats, labels = [], []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            feats.append([float(v) for v in row[:-1]])
            labels.append(int(float(row[-1])))
    return torch.tensor(feats, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(SEED)

    x_all, y_all = load_csv("train.csv")
    x_test, y_test = load_csv("test.csv")

    # Holdout split of the training file for early stopping (no validation file given).
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(x_all.shape[0], generator=g)
    n_val = int(round(HOLDOUT_FRAC * x_all.shape[0]))
    val_idx = perm[:n_val]
    fit_idx = perm[n_val:]
    x_fit, y_fit = x_all[fit_idx], y_all[fit_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]

    # Standardize with statistics from the fitting part only.
    mean = x_fit.mean(dim=0)
    std = x_fit.std(dim=0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    x_fit = (x_fit - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    model = nn.Sequential(
        nn.Linear(8, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    best_acc = -1.0
    best_epoch = -1
    best_state = None
    epochs_no_improve = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(x_fit.shape[0], generator=g)
        for start in range(0, x_fit.shape[0], BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            optimizer.zero_grad()
            loss = loss_fn(model(x_fit[idx]), y_fit[idx])
            loss.backward()
            optimizer.step()

        val_acc = accuracy(model, x_val, y_val)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, x_test, y_test)

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
