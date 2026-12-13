import copy

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    x = data[:, :8]
    y = data[:, 8].astype(np.int64)
    return x, y


x_train, y_train = load("train.csv")
x_test, y_test = load("test.csv")

# Standardize using training statistics only.
mean = x_train.mean(axis=0)
std = x_train.std(axis=0)
std[std == 0] = 1.0
x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

# No validation file is given: hold out 20% of train.csv as a validation set
# for early stopping. The model trains on the remaining 80%.
p = np.random.default_rng(0).permutation(len(x_train))
k = int(0.8 * len(x_train))
tr_idx, va_idx = p[:k], p[k:]
x_val, y_val = x_train[va_idx], y_train[va_idx]
x_train, y_train = x_train[tr_idx], y_train[tr_idx]

X_train = torch.tensor(x_train, dtype=torch.float32)
Y_train = torch.tensor(y_train, dtype=torch.long)
X_val = torch.tensor(x_val, dtype=torch.float32)
Y_val = torch.tensor(y_val, dtype=torch.long)
X_test = torch.tensor(x_test, dtype=torch.float32)
Y_test = torch.tensor(y_test, dtype=torch.long)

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
n_train = X_train.shape[0]


def accuracy(X, Y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
        return (pred == Y).float().mean().item()


# Monitored accuracy is on the held-out validation split (test.csv is never
# used for model selection).
best_acc = -1.0
best_epoch = -1
best_state = None
wait = 0

for epoch in range(MAX_EPOCHS):
    model.train()
    perm = torch.randperm(n_train)
    for start in range(0, n_train, BATCH_SIZE):
        idx = perm[start:start + BATCH_SIZE]
        optimizer.zero_grad()
        loss = criterion(model(X_train[idx]), Y_train[idx])
        loss.backward()
        optimizer.step()

    monitored = accuracy(X_val, Y_val)
    if monitored > best_acc:
        best_acc = monitored
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1
        if wait >= PATIENCE:
            break

model.load_state_dict(best_state)
test_acc = accuracy(X_test, Y_test)

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
