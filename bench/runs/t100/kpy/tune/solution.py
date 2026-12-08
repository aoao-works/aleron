import numpy as np
import torch
import torch.nn as nn

train_np = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test_np = np.loadtxt("test.csv", delimiter=",", skiprows=1)

X_all = torch.tensor(train_np[:, :10], dtype=torch.float32)
y_all = torch.tensor(train_np[:, 10]).long()
X_test = torch.tensor(test_np[:, :10], dtype=torch.float32)
y_test = torch.tensor(test_np[:, 10]).long()

mean = X_all.mean(dim=0)
std = X_all.std(dim=0)
X_all = (X_all - mean) / std
X_test = (X_test - mean) / std

# Choose the settings on a validation split carved from train.csv (test.csv is only used for the final number).
X_tr = X_all[:480]
y_tr = y_all[:480]
X_va = X_all[480:]
y_va = y_all[480:]


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).float().mean().item()


def train_epochs(model, X, y, lr, epochs, X_eval, y_eval):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    accs = []
    for epoch in range(epochs):
        perm = torch.randperm(len(X))
        for start in range(0, len(X), 32):
            idx = perm[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
        accs.append(accuracy(model, X_eval, y_eval))
    return accs


best_lr = 0.03
best_epochs = 1
best_acc = -1.0
for lr in [0.03, 0.003]:
    torch.manual_seed(0)
    model = make_model()
    accs = train_epochs(model, X_tr, y_tr, lr, 40, X_va, y_va)
    for e in range(40):
        if accs[e] > best_acc:
            best_acc = accs[e]
            best_lr = lr
            best_epochs = e + 1

torch.manual_seed(0)
final_model = make_model()
train_epochs(final_model, X_all, y_all, best_lr, best_epochs, X_test, y_test)
test_acc = accuracy(final_model, X_test, y_test)

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc:.4f}")
