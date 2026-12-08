import numpy as np
import torch
from torch import nn

train = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1)

p = np.random.default_rng(0).permutation(len(train))
k = 480
tr = train[p[:k]]
va = train[p[k:]]

x_tr = torch.tensor(tr[:, :10], dtype=torch.float32)
y_tr = torch.tensor(tr[:, 10], dtype=torch.long)
x_va = torch.tensor(va[:, :10], dtype=torch.float32)
y_va = torch.tensor(va[:, 10], dtype=torch.long)
x_test = torch.tensor(test[:, :10], dtype=torch.float32)
y_test = torch.tensor(test[:, 10], dtype=torch.long)

mean = x_tr.mean(dim=0)
std = x_tr.std(dim=0)
x_tr = (x_tr - mean) / std
x_va = (x_va - mean) / std
x_test = (x_test - mean) / std

n_tr = x_tr.shape[0]

def accuracy(model, x, y):
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
        return (pred == y).float().mean().item()

best_val_acc = -1.0
best_lr = 0.0
best_epochs = 0
best_test_acc = 0.0

for lr in [0.03, 0.003]:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, 41):
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, 32):
            idx = perm[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        val_acc = accuracy(model, x_va, y_va)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_lr = lr
            best_epochs = epoch
            best_test_acc = accuracy(model, x_test, y_test)

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={best_test_acc}")
