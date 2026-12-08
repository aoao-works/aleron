import csv

import torch
import torch.nn as nn


def load_rows(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = []
        for row in reader:
            rows.append([float(v) for v in row])
    return rows


train_rows = load_rows("train.csv")
test_rows = load_rows("test.csv")

train_x = torch.tensor([r[:8] for r in train_rows], dtype=torch.float32)
train_y = torch.tensor([int(r[8]) for r in train_rows], dtype=torch.long)
test_x = torch.tensor([r[:8] for r in test_rows], dtype=torch.float32)
test_y = torch.tensor([int(r[8]) for r in test_rows], dtype=torch.long)

mean = train_x.mean(dim=0)
std = train_x.std(dim=0)
train_x = (train_x - mean) / std
test_x = (test_x - mean) / std

model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 3),
)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

n_train = train_x.shape[0]
batch_size = 32

for epoch in range(30):
    order = torch.randperm(n_train)
    batch_losses = []
    for start in range(0, n_train, batch_size):
        idx = order[start:start + batch_size]
        xb = train_x[idx]
        yb = train_y[idx]
        optimizer.zero_grad()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()
        batch_losses.append(loss.item())
    mean_loss = sum(batch_losses) / len(batch_losses)
    print(f"epoch={epoch} loss={mean_loss}")

with torch.no_grad():
    test_logits = model(test_x)
    predictions = test_logits.argmax(dim=1)
    accuracy = (predictions == test_y).float().mean().item()

print(f"test_acc={accuracy}")
