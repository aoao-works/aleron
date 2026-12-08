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

x_train = torch.tensor(x_train_np, dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.long)
x_test = torch.tensor(x_test_np, dtype=torch.float32)
y_test = torch.tensor(y_test_np, dtype=torch.long)

loss_fn = nn.CrossEntropyLoss()

# Choose the learning rate and epoch count by 5-fold cross-validation on the training rows.
# For each candidate (lr, epochs), train a fresh model on each fold for exactly that many epochs
# and average the validation accuracy over the folds.
n_folds = 5
fold_size = len(x_train) // n_folds
rng = np.random.default_rng(0)
perm = torch.tensor(rng.permutation(len(x_train)), dtype=torch.long)

best_lr = 0.0
best_epochs = 0
best_val = -1.0
for lr in [0.03, 0.003]:
    for epochs in range(1, 41):
        val_sum = 0.0
        for k in range(n_folds):
            val_idx = perm[k * fold_size:(k + 1) * fold_size]
            fit_idx = torch.cat([perm[:k * fold_size], perm[(k + 1) * fold_size:]])
            x_fit = x_train[fit_idx]
            y_fit = y_train[fit_idx]
            x_val = x_train[val_idx]
            y_val = y_train[val_idx]
            torch.manual_seed(k)
            model = make_model()
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            for epoch in range(epochs):
                train_one_epoch(model, opt, loss_fn, x_fit, y_fit)
            val_sum = val_sum + accuracy(model, x_val, y_val)
        mean_val = val_sum / n_folds
        if mean_val > best_val:
            best_val = mean_val
            best_lr = lr
            best_epochs = epochs

# Train the final model on all training rows with the chosen settings.
torch.manual_seed(0)
model = make_model()
opt = torch.optim.Adam(model.parameters(), lr=best_lr)
for epoch in range(best_epochs):
    train_one_epoch(model, opt, loss_fn, x_train, y_train)

test_acc = accuracy(model, x_test, y_test)

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc}")
