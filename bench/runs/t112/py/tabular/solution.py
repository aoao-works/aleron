import csv

import torch
import torch.nn as nn


def load(path):
    feats = []
    labels = []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            feats.append([float(v) for v in row[:8]])
            labels.append(int(row[8]))
    return feats, labels


def main():
    torch.manual_seed(0)

    train_x, train_y = load("train.csv")
    test_x, test_y = load("test.csv")

    n_feat = len(train_x[0])
    n_train = len(train_x)

    # Standardize with training-set statistics only.
    means = [sum(r[j] for r in train_x) / n_train for j in range(n_feat)]
    stds = []
    for j in range(n_feat):
        var = sum((r[j] - means[j]) ** 2 for r in train_x) / n_train
        std = var ** 0.5
        stds.append(std if std > 0 else 1.0)

    def standardize(rows):
        return [[(r[j] - means[j]) / stds[j] for j in range(n_feat)] for r in rows]

    xtr = torch.tensor(standardize(train_x), dtype=torch.float32)
    ytr = torch.tensor(train_y, dtype=torch.long)
    xte = torch.tensor(standardize(test_x), dtype=torch.float32)
    yte = torch.tensor(test_y, dtype=torch.long)

    model = nn.Sequential(
        nn.Linear(n_feat, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    batch_size = 32
    epochs = 30

    for epoch in range(epochs):
        perm = torch.randperm(n_train)
        batch_losses = []
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            xb = xtr[idx]
            yb = ytr[idx]
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        mean_loss = sum(batch_losses) / len(batch_losses)
        print(f"epoch={epoch} loss={mean_loss}")

    model.eval()
    with torch.no_grad():
        preds = model(xte).argmax(dim=1)
        acc = (preds == yte).float().mean().item()
    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
