import numpy as np
import torch

train = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1)

X_train = torch.tensor(train[:, 0:8], dtype=torch.float32)
y_train = torch.tensor(train[:, 8], dtype=torch.int64)
X_test = torch.tensor(test[:, 0:8], dtype=torch.float32)
y_test = torch.tensor(test[:, 8], dtype=torch.int64)

mean = X_train.mean(dim=0)
std = X_train.std(dim=0)
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# No validation file is given: hold out 20% of the training rows for early stopping.
split_perm = torch.randperm(X_train.shape[0], generator=torch.Generator().manual_seed(0))
n_val = 160
X_val = X_train[split_perm[:n_val]]
y_val = y_train[split_perm[:n_val]]
X_train = X_train[split_perm[n_val:]]
y_train = y_train[split_perm[n_val:]]

torch.manual_seed(0)
model = torch.nn.Sequential(
    torch.nn.Linear(8, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, 3),
)
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

n = X_train.shape[0]
best_acc = -1.0
best_epoch = 0
best_test_acc = 0.0
bad_epochs = 0

for epoch in range(50):
    perm = torch.randperm(n)
    for start in range(0, n, 32):
        idx = perm[start:start + 32]
        optimizer.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        val_acc = (model(X_val).argmax(dim=1) == y_val).float().mean().item()
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_test_acc = (model(X_test).argmax(dim=1) == y_test).float().mean().item()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= 5:
                break

print(f"best_epoch={best_epoch}")
print(f"test_acc={best_test_acc}")
