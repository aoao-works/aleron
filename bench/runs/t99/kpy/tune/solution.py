import numpy as np
import torch
import torch.nn as nn

train = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1)

X_all = torch.tensor(train[:, 0:10], dtype=torch.float32)
y_all = torch.tensor(train[:, 10], dtype=torch.long)
X_test = torch.tensor(test[:, 0:10], dtype=torch.float32)
y_test = torch.tensor(test[:, 10], dtype=torch.long)

# standardize with the training statistics
mean = X_all.mean(dim=0)
std = X_all.std(dim=0)
X_all = (X_all - mean) / std
X_test = (X_test - mean) / std

# hold out the last 150 training rows as a validation set for choosing settings
X_fit = X_all[0:450]
y_fit = y_all[0:450]
X_val = X_all[450:600]
y_val = y_all[450:600]


def search(lr, Xa, ya, Xb, yb, max_epochs):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = Xa.shape[0]
    best = -1.0
    best_ep = 0
    for e in range(max_epochs):
        perm = torch.randperm(n)
        for start in range(0, n, 32):
            idx = perm[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xa[idx]), ya[idx])
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = model(Xb).argmax(dim=1)
            acc = (pred == yb).float().mean().item()
        if acc > best:
            best = acc
            best_ep = e + 1
    return best, best_ep


def fit_model(lr, Xa, ya, epochs):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = Xa.shape[0]
    for e in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, 32):
            idx = perm[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xa[idx]), ya[idx])
            loss.backward()
            opt.step()
    return model


best_acc = -1.0
best_lr = 0.0
best_epochs = 0
for lr in [0.03, 0.003]:
    acc, ep = search(lr, X_fit, y_fit, X_val, y_val, 40)
    if acc > best_acc:
        best_acc = acc
        best_lr = lr
        best_epochs = ep

# retrain on all training rows with the chosen settings and evaluate on test
final_model = fit_model(best_lr, X_all, y_all, best_epochs)
with torch.no_grad():
    test_pred = final_model(X_test).argmax(dim=1)
    test_acc = (test_pred == y_test).float().mean().item()

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc}")
