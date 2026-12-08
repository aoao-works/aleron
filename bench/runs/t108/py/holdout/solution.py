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

# Standardize with statistics from the training set only.
mean = x_train.mean(axis=0)
std = x_train.std(axis=0)
std[std == 0] = 1.0
x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

xtr = torch.tensor(x_train, dtype=torch.float32)
ytr = torch.tensor(y_train, dtype=torch.int64)
xte = torch.tensor(x_test, dtype=torch.float32)
yte = torch.tensor(y_test, dtype=torch.int64)

model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 3),
)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


def accuracy(net, x, y):
    net.eval()
    with torch.no_grad():
        pred = net(x).argmax(dim=1)
    net.train()
    return (pred == y).float().mean().item()


# No validation file is given: the monitored accuracy is the accuracy on the training set.
n = xtr.shape[0]
batch_size = 32
max_epochs = 50
patience = 5

best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0

for epoch in range(max_epochs):
    model.train()
    perm = torch.randperm(n)
    for start in range(0, n, batch_size):
        idx = perm[start:start + batch_size]
        optimizer.zero_grad()
        loss = loss_fn(model(xtr[idx]), ytr[idx])
        loss.backward()
        optimizer.step()

    monitored = accuracy(model, xtr, ytr)
    if monitored > best_acc:
        best_acc = monitored
        best_epoch = epoch
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= patience:
            break

model.load_state_dict(best_state)
test_acc = accuracy(model, xte, yte)

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc:.4f}")
