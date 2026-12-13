import copy

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)

# Load data (header line skipped; last column is the integer label).
train = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float64)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float64)

X_train = train[:, :8]
y_train = train[:, 8].astype(np.int64)
X_test = test[:, :8]
y_test = test[:, 8].astype(np.int64)

# Standardize features using training-set statistics.
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1.0
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 3),
)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

MAX_EPOCHS = 50
PATIENCE = 5
BATCH_SIZE = 32
n_train = X_train_t.shape[0]


def accuracy(X, y):
    model.eval()
    with torch.no_grad():
        preds = model(X).argmax(dim=1)
    model.train()
    return (preds == y).float().mean().item()


# No validation file is given, so the monitored accuracy is the training accuracy.
best_acc = -1.0
best_epoch = -1
best_state = None
epochs_without_improvement = 0

for epoch in range(MAX_EPOCHS):
    model.train()
    perm = torch.randperm(n_train)
    for start in range(0, n_train, BATCH_SIZE):
        idx = perm[start:start + BATCH_SIZE]
        optimizer.zero_grad()
        loss = criterion(model(X_train_t[idx]), y_train_t[idx])
        loss.backward()
        optimizer.step()

    monitored = accuracy(X_train_t, y_train_t)
    if monitored > best_acc:
        best_acc = monitored
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1
        if epochs_without_improvement >= PATIENCE:
            break

model.load_state_dict(best_state)
test_acc = accuracy(X_test_t, y_test_t)

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
