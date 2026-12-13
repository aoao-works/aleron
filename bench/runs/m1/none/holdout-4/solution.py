import copy

import numpy as np
import torch
import torch.nn as nn

SEED = 0
HOLDOUT_FRAC = 0.2
BATCH_SIZE = 32
MAX_EPOCHS = 50
PATIENCE = 5

torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    x = data[:, :8].astype(np.float32)
    y = data[:, 8].astype(np.int64)
    return x, y


x_train_all, y_train_all = load("train.csv")
x_test, y_test = load("test.csv")

# No validation file is given: hold out a fraction of train.csv for early stopping.
perm = rng.permutation(len(x_train_all))
n_hold = int(round(HOLDOUT_FRAC * len(x_train_all)))
hold_idx = perm[:n_hold]
fit_idx = perm[n_hold:]

x_fit, y_fit = x_train_all[fit_idx], y_train_all[fit_idx]
x_val, y_val = x_train_all[hold_idx], y_train_all[hold_idx]

# Standardize using statistics from the fitting part only (no leakage into holdout/test).
mean = x_fit.mean(axis=0)
std = x_fit.std(axis=0)
std[std == 0] = 1.0


def standardize(x):
    return torch.from_numpy(((x - mean) / std).astype(np.float32))


X_fit = standardize(x_fit)
Y_fit = torch.from_numpy(y_fit)
X_val = standardize(x_val)
Y_val = torch.from_numpy(y_val)
X_test = standardize(x_test)
Y_test = torch.from_numpy(y_test)

model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 3),
)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


@torch.no_grad()
def accuracy(X, Y):
    model.eval()
    pred = model(X).argmax(dim=1)
    return (pred == Y).float().mean().item()


gen = torch.Generator()
gen.manual_seed(SEED)

best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0

for epoch in range(MAX_EPOCHS):
    model.train()
    order = torch.randperm(len(X_fit), generator=gen)
    for start in range(0, len(X_fit), BATCH_SIZE):
        idx = order[start:start + BATCH_SIZE]
        optimizer.zero_grad()
        loss = loss_fn(model(X_fit[idx]), Y_fit[idx])
        loss.backward()
        optimizer.step()

    val_acc = accuracy(X_val, Y_val)
    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            break

model.load_state_dict(best_state)
test_acc = accuracy(X_test, Y_test)

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc:.4f}")
