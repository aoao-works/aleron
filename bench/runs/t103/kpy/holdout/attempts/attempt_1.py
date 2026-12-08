import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)

# Load the data (one header line, then 8 features and the label).
train_all = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test_all = np.loadtxt("test.csv", delimiter=",", skiprows=1)

X_all = train_all[:, 0:8]
y_all = train_all[:, 8].astype(np.int64)
X_test_np = test_all[:, 0:8]
y_test_np = test_all[:, 8].astype(np.int64)

# No validation file is given: hold out 20% of train.csv as the validation
# set that early stopping monitors. The test set is used only once, at the end.
perm = np.random.permutation(len(X_all))
n_val = len(X_all) // 5
val_idx = perm[:n_val]
fit_idx = perm[n_val:]

X_fit_np = X_all[fit_idx]
y_fit_np = y_all[fit_idx]
X_val_np = X_all[val_idx]
y_val_np = y_all[val_idx]

# Standardize with the statistics of the fitting part only.
mean = X_fit_np.mean(axis=0)
std = X_fit_np.std(axis=0)

X_fit = torch.tensor((X_fit_np - mean) / std, dtype=torch.float32)
y_fit = torch.tensor(y_fit_np, dtype=torch.long)
X_val = torch.tensor((X_val_np - mean) / std, dtype=torch.float32)
y_val = torch.tensor(y_val_np, dtype=torch.long)
X_test = torch.tensor((X_test_np - mean) / std, dtype=torch.float32)
y_test = torch.tensor(y_test_np, dtype=torch.long)

model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 3),
)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


def accuracy(X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).float().mean().item()


best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0
n_fit = len(X_fit)

for epoch in range(50):
    model.train()
    order = torch.randperm(n_fit)
    for start in range(0, n_fit, 32):
        idx = order[start:start + 32]
        optimizer.zero_grad()
        loss = loss_fn(model(X_fit[idx]), y_fit[idx])
        loss.backward()
        optimizer.step()

    val_acc = accuracy(X_val, y_val)
    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= 5:
            break

model.load_state_dict(best_state)
test_acc = accuracy(X_test, y_test)

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
