import numpy as np
import torch
import torch.nn as nn

train_all = np.loadtxt("train.csv", delimiter=",", skiprows=1)  # cols=11 rows=600
test_all = np.loadtxt("test.csv", delimiter=",", skiprows=1)  # cols=11 rows=300

# Standardize all features with the training statistics.
mean = train_all[:, :10].mean(axis=0)
std = train_all[:, :10].std(axis=0)
Xnp = (train_all[:, :10] - mean) / std
ynp = train_all[:, 10].astype(np.int64)
Xtest = torch.tensor((test_all[:, :10] - mean) / std, dtype=torch.float32)
ytest = torch.tensor(test_all[:, 10].astype(np.int64))

# 5 folds over the training rows (balanced, random).
rng = np.random.default_rng(0)
n_rows = train_all.shape[0]
folds = rng.permutation(np.arange(n_rows) % 5)


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
        return (pred == y).float().mean().item()


def train(Xtr, ytr, lr, Xev, yev):
    # Trains for 40 epochs and returns the accuracy on (Xev, yev) after each epoch.
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = Xtr.shape[0]
    curve = torch.zeros(40)
    for epoch in range(40):
        order = torch.randperm(n)
        for i in range(0, n, 32):
            idx = order[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        acc = accuracy(model, Xev, yev)
        curve = curve + (torch.arange(40) == epoch).float() * acc
    return curve


total_a = torch.zeros(40)
total_b = torch.zeros(40)
for k in range(5):
    Xtr = torch.tensor(Xnp[folds != k], dtype=torch.float32)
    ytr = torch.tensor(ynp[folds != k])
    Xva = torch.tensor(Xnp[folds == k], dtype=torch.float32)
    yva = torch.tensor(ynp[folds == k])
    total_a = total_a + train(Xtr, ytr, 0.03, Xva, yva)
    total_b = total_b + train(Xtr, ytr, 0.003, Xva, yva)

mean_a = total_a / 5
mean_b = total_b / 5
best_a = mean_a.argmax().item()
best_b = mean_b.argmax().item()
best_lr = 0.03
best_epochs = best_a + 1
if mean_a[best_a].item() < mean_b[best_b].item():
    best_lr = 0.003
    best_epochs = best_b + 1

# Retrain on all training rows with the chosen lr; report test accuracy after the chosen number of epochs.
Xall = torch.tensor(Xnp, dtype=torch.float32)
yall = torch.tensor(ynp)
test_curve = train(Xall, yall, best_lr, Xtest, ytest)
test_acc = test_curve[best_epochs - 1].item()

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc:.4f}")
