import copy

import numpy as np
import torch
from torch import nn

torch.manual_seed(0)
np.random.seed(0)

# No validation file is given, so the monitored accuracy is the accuracy on
# the training data itself (test.csv is only used for the final report).
train = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float64)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float64)

x_train_np, y_train_np = train[:, :8], train[:, 8].astype(np.int64)
x_test_np, y_test_np = test[:, :8], test[:, 8].astype(np.int64)

# Standardize using training statistics only.
mean = x_train_np.mean(axis=0)
std = x_train_np.std(axis=0)
std[std == 0] = 1.0
x_train_np = (x_train_np - mean) / std
x_test_np = (x_test_np - mean) / std

x_train = torch.tensor(x_train_np, dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.long)
x_test = torch.tensor(x_test_np, dtype=torch.float32)
y_test = torch.tensor(y_test_np, dtype=torch.long)

model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 3),
)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

BATCH_SIZE = 32
MAX_EPOCHS = 50
PATIENCE = 5
n_train = x_train.shape[0]


def accuracy(x, y):
    model.eval()
    with torch.no_grad():
        preds = model(x).argmax(dim=1)
        return (preds == y).float().mean().item()


best_acc = -float("inf")
best_epoch = -1
best_state = None
bad_epochs = 0
generator = torch.Generator()
generator.manual_seed(0)

for epoch in range(MAX_EPOCHS):
    model.train()
    perm = torch.randperm(n_train, generator=generator)
    for start in range(0, n_train, BATCH_SIZE):
        idx = perm[start:start + BATCH_SIZE]
        optimizer.zero_grad()
        loss = loss_fn(model(x_train[idx]), y_train[idx])
        loss.backward()
        optimizer.step()

    monitored = accuracy(x_train, y_train)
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
test_acc = accuracy(x_test, y_test)

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
