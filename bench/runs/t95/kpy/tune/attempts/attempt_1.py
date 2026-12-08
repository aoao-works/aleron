import numpy as np
import torch
from torch import nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    x = data[:, :10]
    y = data[:, 10].astype(np.int64)
    return x, y


train_x_np, train_y_np = load("train.csv")
test_x_np, test_y_np = load("test.csv")

mean = train_x_np.mean(axis=0)
std = train_x_np.std(axis=0)
train_x_np = (train_x_np - mean) / std
test_x_np = (test_x_np - mean) / std

train_x = torch.from_numpy(train_x_np).float()
train_y = torch.from_numpy(train_y_np)
test_x = torch.from_numpy(test_x_np).float()
test_y = torch.from_numpy(test_y_np)

# Hold out 20% of the training rows as a validation set for choosing lr and epochs.
rng = np.random.default_rng(0)
perm = rng.permutation(train_x.shape[0])
val_idx = torch.from_numpy(perm[:120])
fit_idx = torch.from_numpy(perm[120:])
fit_x = train_x[fit_idx]
fit_y = train_y[fit_idx]
val_x = train_x[val_idx]
val_y = train_y[val_idx]


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1)
    return (pred == y).float().mean().item()


def train_one_epoch(model, opt, loss_fn, x, y):
    model.train()
    n = x.shape[0]
    order = torch.randperm(n)
    for start in range(0, n, 32):
        idx = order[start:start + 32]
        opt.zero_grad()
        loss = loss_fn(model(x[idx]), y[idx])
        loss.backward()
        opt.step()


loss_fn = nn.CrossEntropyLoss()

best_acc = -1.0
best_lr = 0.0
best_epochs = 0
for lr in [0.03, 0.003]:
    torch.manual_seed(0)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(40):
        train_one_epoch(model, opt, loss_fn, fit_x, fit_y)
        acc = accuracy(model, val_x, val_y)
        if acc > best_acc:
            best_acc = acc
            best_lr = lr
            best_epochs = epoch + 1

# Retrain on all training rows with the chosen settings and score on the test set.
torch.manual_seed(0)
final_model = make_model()
final_opt = torch.optim.Adam(final_model.parameters(), lr=best_lr)
for epoch in range(best_epochs):
    train_one_epoch(final_model, final_opt, loss_fn, train_x, train_y)
test_acc = accuracy(final_model, test_x, test_y)

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc:.4f}")
