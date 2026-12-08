import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)

train_np = np.loadtxt("train.csv", delimiter=",", skiprows=1)  # cols=9
test_np = np.loadtxt("test.csv", delimiter=",", skiprows=1)  # cols=9

# No validation file is given: hold out 20% of train.csv for early stopping.
perm_rows = np.random.default_rng(0).permutation(len(train_np))
k = 640
fit_np = train_np[perm_rows[:k]]
val_np = train_np[perm_rows[k:]]

x_fit = torch.tensor(fit_np[:, 0:8], dtype=torch.float32)
y_fit = torch.tensor(fit_np[:, 8], dtype=torch.long)
x_val = torch.tensor(val_np[:, 0:8], dtype=torch.float32)
y_val = torch.tensor(val_np[:, 8], dtype=torch.long)
x_test = torch.tensor(test_np[:, 0:8], dtype=torch.float32)
y_test = torch.tensor(test_np[:, 8], dtype=torch.long)

mean = x_fit.mean(dim=0)
std = x_fit.std(dim=0)
x_fit = (x_fit - mean) / std
x_val = (x_val - mean) / std
x_test = (x_test - mean) / std

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

n_fit = x_fit.shape[0]
best_acc = -1.0
best_epoch = -1
best_test_acc = 0.0
bad_epochs = 0

for epoch in range(50):
    epoch_perm = torch.randperm(n_fit)
    for start in range(0, n_fit, 32):
        idx = epoch_perm[start:start + 32]
        optimizer.zero_grad()
        loss = loss_fn(model(x_fit[idx]), y_fit[idx])
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        val_pred = model(x_val).argmax(dim=1)
        val_acc = (val_pred == y_val).float().mean().item()

    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch
        bad_epochs = 0
        with torch.no_grad():
            test_pred = model(x_test).argmax(dim=1)
            best_test_acc = (test_pred == y_test).float().mean().item()
    else:
        bad_epochs += 1
        if bad_epochs >= 5:
            break

print(f"best_epoch={best_epoch}")
print(f"test_acc={best_test_acc}")
