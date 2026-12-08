import numpy as np
import torch
from torch import nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    x = data[:, :10]
    y = data[:, 10].astype(np.int64)
    return x, y


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def train_one_epoch(model, opt, loss_fn, x, y):
    model.train()
    order = torch.randperm(len(x))
    for start in range(0, len(x), 32):
        idx = order[start:start + 32]
        opt.zero_grad()
        loss = loss_fn(model(x[idx]), y[idx])
        loss.backward()
        opt.step()


x_train_np, y_train_np = load("train.csv")
x_test_np, y_test_np = load("test.csv")

# Standardize with statistics from the training rows only.
mean = x_train_np.mean(axis=0)
std = x_train_np.std(axis=0)
x_train_np = (x_train_np - mean) / std
x_test_np = (x_test_np - mean) / std

x_all = torch.tensor(x_train_np, dtype=torch.float32)
y_all = torch.tensor(y_train_np, dtype=torch.long)
x_test = torch.tensor(x_test_np, dtype=torch.float32)
y_test = torch.tensor(y_test_np, dtype=torch.long)

# Hold out 20% of the training rows as a validation set for choosing lr and epochs.
rng = np.random.default_rng(0)
perm = torch.tensor(rng.permutation(len(x_all)), dtype=torch.long)
n_val = len(x_all) // 5
val_idx = perm[:n_val]
fit_idx = perm[n_val:]
x_fit, y_fit = x_all[fit_idx], y_all[fit_idx]
x_val, y_val = x_all[val_idx], y_all[val_idx]

loss_fn = nn.CrossEntropyLoss()

best_lr = 0.0
best_epochs = 0
best_val = -1.0
for lr in [0.03, 0.003]:
    torch.manual_seed(0)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, 41):
        train_one_epoch(model, opt, loss_fn, x_fit, y_fit)
        val_acc = accuracy(model, x_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_lr = lr
            best_epochs = epoch

# Train the final model on all training rows with the chosen settings.
torch.manual_seed(0)
model = make_model()
opt = torch.optim.Adam(model.parameters(), lr=best_lr)
for epoch in range(best_epochs):
    train_one_epoch(model, opt, loss_fn, x_all, y_all)

test_acc = accuracy(model, x_test, y_test)

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc}")
