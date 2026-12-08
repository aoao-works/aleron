import copy

import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    x = data[:, :20]
    y = data[:, 20].astype(np.int64)
    return x, y


torch.manual_seed(0)
np.random.seed(0)

x_train, y_train = load("train.csv")
x_val, y_val = load("val.csv")
x_test, y_test = load("test.csv")

mean = x_train.mean(axis=0)
std = x_train.std(axis=0)
x_train = (x_train - mean) / std
x_val = (x_val - mean) / std
x_test = (x_test - mean) / std

x_train_t = torch.tensor(x_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
x_val_t = torch.tensor(x_val, dtype=torch.float32)
x_test_t = torch.tensor(x_test, dtype=torch.float32)

model = nn.Sequential(
    nn.Linear(20, 64),
    nn.ReLU(),
    nn.Dropout(p=0.5),
    nn.Linear(64, 4),
)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

n_train = x_train_t.shape[0]
batch_size = 20
epochs = 60

best_acc = -1.0
best_epoch = -1
best_state = None

for e in range(epochs):
    model.train()
    perm = torch.randperm(n_train)
    for start in range(0, n_train, batch_size):
        idx = perm[start:start + batch_size]
        optimizer.zero_grad()
        loss = loss_fn(model(x_train_t[idx]), y_train_t[idx])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        pred = model(x_val_t).argmax(dim=1).numpy()
    val_acc = float(np.sum(pred == y_val)) / len(y_val)
    print(f"epoch={e} val_acc={val_acc}")

    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = e
        best_state = copy.deepcopy(model.state_dict())

print(f"best_epoch={best_epoch}")

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    pred_test = model(x_test_t).argmax(dim=1).numpy()
test_acc = float(np.sum(pred_test == y_test)) / len(y_test)
print(f"test_acc={test_acc}")
