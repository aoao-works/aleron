import numpy as np
import torch
import torch.nn as nn

train_all = np.loadtxt("train.csv", delimiter=",", skiprows=1)  # cols=11
test_all = np.loadtxt("test.csv", delimiter=",", skiprows=1)  # cols=11

# Hold out 120 of the 600 training rows for choosing lr and epochs; the test set is only reported.
rng = np.random.default_rng(0)
perm = rng.permutation(600)
fit = train_all[perm[:480]]
val = train_all[perm[480:]]

# Standardize with statistics from the fitting rows only.
mean = fit[:, :10].mean(axis=0)
std = fit[:, :10].std(axis=0)

Xfit = torch.tensor((fit[:, :10] - mean) / std, dtype=torch.float32)
yfit = torch.tensor(fit[:, 10].astype(np.int64))
Xval = torch.tensor((val[:, :10] - mean) / std, dtype=torch.float32)
yval = torch.tensor(val[:, 10].astype(np.int64))
Xtest = torch.tensor((test_all[:, :10] - mean) / std, dtype=torch.float32)
ytest = torch.tensor(test_all[:, 10].astype(np.int64))


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
        return (pred == y).float().mean().item()


best_val = -1.0
best_lr = 0.0
best_epochs = 0
best_test = 0.0

for lr in [0.03, 0.003]:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, 41):
        order = torch.randperm(480)
        for i in range(0, 480, 32):
            idx = order[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xfit[idx]), yfit[idx])
            loss.backward()
            opt.step()
        val_acc = accuracy(model, Xval, yval)
        if val_acc > best_val:
            best_val = val_acc
            best_lr = lr
            best_epochs = epoch
            best_test = accuracy(model, Xtest, ytest)

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={best_test:.4f}")
