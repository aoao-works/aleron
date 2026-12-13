import copy

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)

# Load data (header line, then 8 features f0..f7, then integer label).
train = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float64)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float64)

X_train, y_train = train[:, :8], train[:, 8].astype(np.int64)
X_test, y_test = test[:, :8], test[:, 8].astype(np.int64)

# Standardize using training statistics only.
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1.0
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

Xtr = torch.tensor(X_train, dtype=torch.float32)
ytr = torch.tensor(y_train, dtype=torch.long)
Xte = torch.tensor(X_test, dtype=torch.float32)
yte = torch.tensor(y_test, dtype=torch.long)

model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 3),
)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

BATCH_SIZE = 32
MAX_EPOCHS = 50
PATIENCE = 5


@torch.no_grad()
def accuracy(X, y):
    model.eval()
    preds = model(X).argmax(dim=1)
    return (preds == y).float().mean().item()


# No validation file is given, so the monitored accuracy is the accuracy
# on the training data (evaluated after each epoch).
best_acc = -float("inf")
best_epoch = -1
best_state = None
bad_epochs = 0

n = Xtr.shape[0]
for epoch in range(MAX_EPOCHS):
    model.train()
    perm = torch.randperm(n)
    for start in range(0, n, BATCH_SIZE):
        idx = perm[start:start + BATCH_SIZE]
        optimizer.zero_grad()
        loss = criterion(model(Xtr[idx]), ytr[idx])
        loss.backward()
        optimizer.step()

    monitored = accuracy(Xtr, ytr)
    if monitored > best_acc:
        best_acc = monitored
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            break

model.load_state_dict(best_state)
test_acc = accuracy(Xte, yte)

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc:.4f}")
