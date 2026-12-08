import numpy as np
import torch
import torch.nn as nn

train_np = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test_np = np.loadtxt("test.csv", delimiter=",", skiprows=1)

X_train = train_np[:, :10]
y_train = train_np[:, 10].astype(np.int64)
X_test = test_np[:, :10]
y_test = test_np[:, 10].astype(np.int64)

# Standardize every feature with the training-set mean and standard deviation.
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

Xtr = torch.tensor(X_train, dtype=torch.float32)
ytr = torch.tensor(y_train)
Xte = torch.tensor(X_test, dtype=torch.float32)
yte = torch.tensor(y_test)

# Hold out 120 training rows as a validation set for choosing lr and epochs.
torch.manual_seed(0)
perm = torch.randperm(600)
val_idx = perm[:120]
fit_idx = perm[120:]
Xfit = Xtr[fit_idx]
yfit = ytr[fit_idx]
Xval = Xtr[val_idx]
yval = ytr[val_idx]


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
        return (pred == y).float().mean().item()


def train(X, y, lr, epochs, Xe, ye):
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = X.shape[0]
    accs = []
    for epoch in range(epochs):
        order = torch.randperm(n)
        for start in range(0, n, 32):
            idx = order[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
        accs.append(accuracy(model, Xe, ye))
    return model, accs


best_acc = -1.0
best_lr = 0.0
best_epochs = 0
for lr in [0.03, 0.003]:
    model, val_accs = train(Xfit, yfit, lr, 40, Xval, yval)
    for e in range(40):
        if val_accs[e] > best_acc:
            best_acc = val_accs[e]
            best_lr = lr
            best_epochs = e + 1

# Retrain on all 600 training rows with the chosen settings and score on test.
final_model, _ = train(Xtr, ytr, best_lr, best_epochs, Xte, yte)
test_acc = accuracy(final_model, Xte, yte)

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc:.4f}")
