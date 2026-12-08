import numpy as np
import torch
import torch.nn as nn

full_train = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1)

# Hold out the last 120 of the 600 training rows as a validation set; the choice of
# learning rate and epochs is made on validation accuracy, never on test.csv.
X_fit_np = full_train[0:480, 0:10]
y_fit_np = full_train[0:480, 10].astype(int)
X_val_np = full_train[480:600, 0:10]
y_val_np = full_train[480:600, 10].astype(int)
X_test_np = test[:, 0:10]
y_test_np = test[:, 10].astype(int)

# Standardize every feature with the mean and standard deviation of the fitting rows.
mean = X_fit_np.mean(axis=0)
std = X_fit_np.std(axis=0)
X_fit_np = (X_fit_np - mean) / std
X_val_np = (X_val_np - mean) / std
X_test_np = (X_test_np - mean) / std

X_fit = torch.tensor(X_fit_np, dtype=torch.float32)
y_fit = torch.tensor(y_fit_np, dtype=torch.long)
X_val = torch.tensor(X_val_np, dtype=torch.float32)
y_val = torch.tensor(y_val_np, dtype=torch.long)
X_test = torch.tensor(X_test_np, dtype=torch.float32)
y_test = torch.tensor(y_test_np, dtype=torch.long)

n = X_fit.shape[0]
loss_fn = nn.CrossEntropyLoss()


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).float().mean().item()


def train_epoch(model, opt):
    # One pass over the fitting rows in minibatches of 32, reshuffled every epoch.
    perm = torch.randperm(n)
    for start in range(0, n, 32):
        idx = perm[start:start + 32]
        opt.zero_grad()
        loss = loss_fn(model(X_fit[idx]), y_fit[idx])
        loss.backward()
        opt.step()


lrs = [0.03, 0.003]
max_epochs = 40
best_val = -1.0
best_lr = 0.0
best_epochs = 0

for lr in lrs:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, max_epochs + 1):
        train_epoch(model, opt)
        val_acc = accuracy(model, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_lr = lr
            best_epochs = epoch

# Retrain with the chosen settings. The seeds are the same, so this reproduces
# the model that scored best_val after best_epochs epochs.
torch.manual_seed(0)
final_model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
final_opt = torch.optim.Adam(final_model.parameters(), lr=best_lr)
for epoch in range(best_epochs):
    train_epoch(final_model, final_opt)

test_acc = accuracy(final_model, X_test, y_test)

print("lr=" + str(best_lr))
print("epochs=" + str(best_epochs))
print("test_acc=" + str(test_acc))
