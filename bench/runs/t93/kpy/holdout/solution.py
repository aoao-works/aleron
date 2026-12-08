import copy
import numpy as np
import torch
import torch.nn as nn

train_data = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test_data = np.loadtxt("test.csv", delimiter=",", skiprows=1)

all_x = train_data[:, 0:8]
all_y = train_data[:, 8]
test_x = test_data[:, 0:8]
test_y = test_data[:, 8]

perm = np.random.default_rng(0).permutation(len(all_x))
k = 640
tr_idx = perm[:k]
va_idx = perm[k:]

tr_x = all_x[tr_idx]
tr_y = all_y[tr_idx]
va_x = all_x[va_idx]
va_y = all_y[va_idx]

mean = tr_x.mean(axis=0)
std = tr_x.std(axis=0)
tr_x = (tr_x - mean) / std
va_x = (va_x - mean) / std
test_x = (test_x - mean) / std

X_train = torch.tensor(tr_x, dtype=torch.float32)
Y_train = torch.tensor(tr_y, dtype=torch.long)
X_val = torch.tensor(va_x, dtype=torch.float32)
Y_val = torch.tensor(va_y, dtype=torch.long)
X_test = torch.tensor(test_x, dtype=torch.float32)
Y_test = torch.tensor(test_y, dtype=torch.long)

model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 3),
)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

rng = np.random.default_rng(1)
n_train = X_train.shape[0]

def accuracy(x, y):
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1)
        return (pred == y).float().mean().item()

best_acc = -1.0
best_epoch = 0
best_state = None
bad_epochs = 0

for epoch in range(50):
    order = torch.tensor(rng.permutation(n_train), dtype=torch.long)
    for start in range(0, n_train, 32):
        idx = order[start:start + 32]
        optimizer.zero_grad()
        loss = loss_fn(model(X_train[idx]), Y_train[idx])
        loss.backward()
        optimizer.step()

    val_acc = accuracy(X_val, Y_val)
    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= 5:
            break

model.load_state_dict(best_state)
print(f"best_epoch={best_epoch}")
test_acc = accuracy(X_test, Y_test)
print(f"test_acc={test_acc}")
