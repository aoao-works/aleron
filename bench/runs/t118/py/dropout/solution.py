import copy

import numpy as np
import torch
from torch import nn


def load(path):
    arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    return arr[:, :-1].astype(np.float32), arr[:, -1].astype(np.int64)


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    model.train()
    return (pred == y).float().mean().item()


X_train, y_train = load("train.csv")
X_val, y_val = load("val.csv")
X_test, y_test = load("test.csv")

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1.0
X_train = torch.from_numpy((X_train - mean) / std)
X_val = torch.from_numpy((X_val - mean) / std)
X_test = torch.from_numpy((X_test - mean) / std)
y_train = torch.from_numpy(y_train)
y_val = torch.from_numpy(y_val)
y_test = torch.from_numpy(y_test)

torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(20, 64),
    nn.ReLU(),
    nn.Dropout(p=0.5),
    nn.Linear(64, 4),
)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
gen = torch.Generator().manual_seed(0)

best_val = -1.0
best_epoch = -1
best_state = None
for epoch in range(60):
    order = torch.randperm(len(X_train), generator=gen)
    for i in range(0, len(X_train), 20):
        idx = order[i:i + 20]
        opt.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        opt.step()
    val_acc = accuracy(model, X_val, y_val)
    print(f"epoch={epoch} val_acc={val_acc}")
    if val_acc > best_val:
        best_val = val_acc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())

model.load_state_dict(best_state)
print(f"best_epoch={best_epoch}")
print(f"test_acc={accuracy(model, X_test, y_test)}")
