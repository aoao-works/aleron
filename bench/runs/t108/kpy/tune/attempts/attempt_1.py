import numpy as np
import torch
from torch import nn

torch.manual_seed(0)

data = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1)

fit = data[:480]
val = data[480:]

x_fit = torch.tensor(fit[:, 0:10], dtype=torch.float32)
y_fit = torch.tensor(fit[:, 10], dtype=torch.int64)
x_val = torch.tensor(val[:, 0:10], dtype=torch.float32)
y_val = torch.tensor(val[:, 10], dtype=torch.int64)
x_test = torch.tensor(test[:, 0:10], dtype=torch.float32)
y_test = torch.tensor(test[:, 10], dtype=torch.int64)

mean = x_fit.mean(dim=0)
std = x_fit.std(dim=0)
x_fit = (x_fit - mean) / std
x_val = (x_val - mean) / std
x_test = (x_test - mean) / std

best_val = -1.0
best_lr = 0.0
best_epochs = 0
best_test = 0.0

for lr in [0.03, 0.003]:
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, 41):
        order = torch.randperm(480)
        for start in range(0, 480, 32):
            idx = order[start:start + 32]
            optimizer.zero_grad()
            loss = loss_fn(model(x_fit[idx]), y_fit[idx])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            val_pred = model(x_val).argmax(dim=1)
            val_acc = (val_pred == y_val).float().mean().item()
            test_pred = model(x_test).argmax(dim=1)
            test_acc = (test_pred == y_test).float().mean().item()
        if val_acc > best_val:
            best_val = val_acc
            best_lr = lr
            best_epochs = epoch
            best_test = test_acc

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={best_test}")
