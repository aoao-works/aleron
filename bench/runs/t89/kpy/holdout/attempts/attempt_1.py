import copy

import numpy as np
import torch
from torch import nn

torch.manual_seed(0)

train_data = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test_data = np.loadtxt("test.csv", delimiter=",", skiprows=1)

all_x = torch.tensor(train_data[:, 0:8], dtype=torch.float32)
all_y = torch.tensor(train_data[:, 8], dtype=torch.long)
test_x = torch.tensor(test_data[:, 0:8], dtype=torch.float32)
test_y = torch.tensor(test_data[:, 8], dtype=torch.long)

# No validation file is given: hold out 20% of train.csv as the validation
# rows used for early stopping. The model trains only on the other 80%.
split = torch.randperm(all_x.shape[0])
n_fit = all_x.shape[0] * 4 // 5
fit_idx = split[:n_fit]
val_idx = split[n_fit:]

train_x = all_x[fit_idx]
train_y = all_y[fit_idx]
val_x = all_x[val_idx]
val_y = all_y[val_idx]

mean = train_x.mean(dim=0)
std = train_x.std(dim=0)
train_x = (train_x - mean) / std
val_x = (val_x - mean) / std
test_x = (test_x - mean) / std

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


def accuracy(net, x, y):
    with torch.no_grad():
        pred = net(x).argmax(dim=1)
        return (pred == y).float().mean().item()


n_train = train_x.shape[0]
best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0

for epoch in range(50):
    model.train()
    order = torch.randperm(n_train)
    for start in range(0, n_train, 32):
        idx = order[start:start + 32]
        optimizer.zero_grad()
        loss = loss_fn(model(train_x[idx]), train_y[idx])
        loss.backward()
        optimizer.step()

    model.eval()
    acc = accuracy(model, val_x, val_y)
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
test_acc = accuracy(model, test_x, test_y)

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
