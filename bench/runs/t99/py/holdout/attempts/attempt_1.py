import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    x = data[:, :8]
    y = data[:, 8].astype(np.int64)
    return x, y


torch.manual_seed(0)

x_train_np, y_train_np = load("train.csv")
x_test_np, y_test_np = load("test.csv")

mean = x_train_np.mean(axis=0)
std = x_train_np.std(axis=0)
std[std == 0] = 1.0

x_train = torch.tensor((x_train_np - mean) / std, dtype=torch.float32)
x_test = torch.tensor((x_test_np - mean) / std, dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.long)
y_test = torch.tensor(y_test_np, dtype=torch.long)

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


def accuracy(x, y):
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
        return (pred == y).float().mean().item()


n_train = x_train.shape[0]
batch_size = 32
max_epochs = 50
patience = 5

best_acc = -1.0
best_epoch = 0
best_state = None
bad_epochs = 0

for epoch in range(max_epochs):
    model.train()
    perm = torch.randperm(n_train)
    for start in range(0, n_train, batch_size):
        idx = perm[start:start + batch_size]
        optimizer.zero_grad()
        loss = loss_fn(model(x_train[idx]), y_train[idx])
        loss.backward()
        optimizer.step()

    # No validation file is given, so the monitored accuracy is the training accuracy.
    model.eval()
    acc = accuracy(x_train, y_train)
    if acc > best_acc:
        best_acc = acc
        best_epoch = epoch
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= patience:
            break

model.load_state_dict(best_state)
model.eval()
test_acc = accuracy(x_test, y_test)

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
