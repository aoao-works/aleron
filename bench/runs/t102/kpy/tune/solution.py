import numpy as np
import torch
from torch import nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    x = torch.tensor(data[:, :10], dtype=torch.float32)
    y = torch.tensor(data[:, 10], dtype=torch.long)
    return x, y


def run(x_fit, y_fit, lr, epochs, x_eval, y_eval):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = x_fit.shape[0]
    accs = []
    for epoch in range(epochs):
        order = torch.randperm(n)
        for start in range(0, n, 32):
            idx = order[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(x_fit[idx]), y_fit[idx])
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = model(x_eval).argmax(dim=1)
        accs.append((pred == y_eval).float().mean().item())
    return accs


x_train, y_train = load("train.csv")
x_test, y_test = load("test.csv")

mean = x_train.mean(dim=0)
std = x_train.std(dim=0)
x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

# Hold out 120 training rows to choose the settings, so test.csv is not used for selection.
gen = torch.Generator().manual_seed(0)
perm = torch.randperm(x_train.shape[0], generator=gen)
x_fit = x_train[perm[:480]]
y_fit = y_train[perm[:480]]
x_val = x_train[perm[480:]]
y_val = y_train[perm[480:]]

best_acc = -1.0
best_lr = 0.0
best_epochs = 0
for lr in [0.03, 0.003]:
    accs = run(x_fit, y_fit, lr, 40, x_val, y_val)
    for epoch in range(40):
        if accs[epoch] > best_acc:
            best_acc = accs[epoch]
            best_lr = lr
            best_epochs = epoch + 1

# Train on all 600 training rows with the chosen settings and evaluate on test.csv.
test_accs = run(x_train, y_train, best_lr, best_epochs, x_test, y_test)
test_acc = test_accs[-1]

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc:.4f}")
