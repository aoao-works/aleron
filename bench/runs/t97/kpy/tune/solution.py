import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    x = data[:, :10]
    y = data[:, 10].astype(np.int64)
    return x, y


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def accuracy(model, x, y):
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    hits = (pred == y).sum().item()
    return hits / x.shape[0]


def train_epoch(model, opt, loss_fn, x, y):
    n = x.shape[0]
    order = torch.randperm(n)
    for start in range(0, n, 32):
        idx = order[start:start + 32]
        opt.zero_grad()
        loss = loss_fn(model(x[idx]), y[idx])
        loss.backward()
        opt.step()


x_train, y_train = load("train.csv")
x_test, y_test = load("test.csv")

mean = x_train.mean(axis=0)
std = x_train.std(axis=0)
x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

X_train = torch.tensor(x_train, dtype=torch.float32)
Y_train = torch.tensor(y_train, dtype=torch.long)
X_test = torch.tensor(x_test, dtype=torch.float32)
Y_test = torch.tensor(y_test, dtype=torch.long)

# Select lr and epochs on a validation split carved out of the training rows.
X_fit = X_train[:480]
Y_fit = Y_train[:480]
X_val = X_train[480:]
Y_val = Y_train[480:]

best_lr = 0.03
best_epochs = 1
best_val = -1.0
for lr in [0.03, 0.003]:
    torch.manual_seed(0)
    model = make_model()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(40):
        train_epoch(model, opt, loss_fn, X_fit, Y_fit)
        acc = accuracy(model, X_val, Y_val)
        if acc > best_val:
            best_val = acc
            best_lr = lr
            best_epochs = epoch + 1

# Retrain on all training rows with the chosen settings and score on the test file.
torch.manual_seed(0)
final_model = make_model()
final_loss = nn.CrossEntropyLoss()
final_opt = torch.optim.Adam(final_model.parameters(), lr=best_lr)
for epoch in range(best_epochs):
    train_epoch(final_model, final_opt, final_loss, X_train, Y_train)

test_acc = accuracy(final_model, X_test, Y_test)

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc}")
