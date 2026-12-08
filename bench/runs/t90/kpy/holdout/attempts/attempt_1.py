import copy
import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    x = data[:, 0:8]
    y = data[:, 8].astype(np.int64)
    return x, y


def accuracy(model, x, y):
    with torch.no_grad():
        logits = model(x)
        pred = torch.argmax(logits, dim=1)
        correct = (pred == y).float()
        return correct.mean().item()


train_x_np, train_y_np = load("train.csv")
test_x_np, test_y_np = load("test.csv")

mean = train_x_np.mean(axis=0)
std = train_x_np.std(axis=0)
train_x_np = (train_x_np - mean) / std
test_x_np = (test_x_np - mean) / std

train_x = torch.tensor(train_x_np, dtype=torch.float32)
train_y = torch.tensor(train_y_np, dtype=torch.long)
test_x = torch.tensor(test_x_np, dtype=torch.float32)
test_y = torch.tensor(test_y_np, dtype=torch.long)

model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 3),
)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

n_train = train_x.shape[0]
best_acc = -1.0
best_epoch = 0
best_state = None
bad_epochs = 0

for epoch in range(50):
    model.train()
    perm = torch.randperm(n_train)
    for start in range(0, n_train, 32):
        idx = perm[start:start + 32]
        optimizer.zero_grad()
        loss = loss_fn(model(train_x[idx]), train_y[idx])
        loss.backward()
        optimizer.step()

    model.eval()
    acc = accuracy(model, train_x, train_y)
    if acc > best_acc:
        best_acc = acc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= 5:
            break

model.load_state_dict(best_state)
model.eval()
print(f"best_epoch={best_epoch}")
test_acc = accuracy(model, test_x, test_y)
print(f"test_acc={test_acc}")
