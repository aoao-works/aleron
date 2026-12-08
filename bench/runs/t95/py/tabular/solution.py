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
    return torch.tensor(feats, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)


def main():
    torch.manual_seed(0)

    x_train, y_train = load("train.csv")
    x_test, y_test = load("test.csv")

    # Standardize using training-set statistics only.
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0)
    std = torch.where(std > 0, std, torch.ones_like(std))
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
    epochs = 30

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(n)
        batch_losses = []
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        mean_loss = sum(batch_losses) / len(batch_losses)
        print(f"epoch={epoch} loss={mean_loss:.6f}")

    model.eval()
    with torch.no_grad():
        preds = model(x_test).argmax(dim=1)
        correct = (preds == y_test).sum().item()
    acc = correct / y_test.shape[0]
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
