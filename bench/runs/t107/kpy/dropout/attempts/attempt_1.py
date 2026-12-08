import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    X = data[:, :20]
    y = data[:, 20].astype(np.int64)
    return X, y


X_train, y_train = load("train.csv")
X_val, y_val = load("val.csv")
X_test, y_test = load("test.csv")

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

Xtr = torch.tensor(X_train, dtype=torch.float32)
ytr = torch.tensor(y_train, dtype=torch.int64)
Xva = torch.tensor(X_val, dtype=torch.float32)
yva = torch.tensor(y_val, dtype=torch.int64)
Xte = torch.tensor(X_test, dtype=torch.float32)
yte = torch.tensor(y_test, dtype=torch.int64)

model = nn.Sequential(
    nn.Linear(20, 64),
    nn.ReLU(),
    nn.Dropout(p=0.5),
    nn.Linear(64, 4),
)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        preds = model(X).argmax(dim=1)
        return (preds == y).float().mean().item()


best_val = -1.0
best_epoch = 0
best_state = None

for epoch in range(60):
    model.train()
    perm = torch.randperm(Xtr.shape[0])
    for i in range(0, Xtr.shape[0], 20):
        idx = perm[i:i + 20]
        optimizer.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        optimizer.step()

    val_acc = accuracy(model, Xva, yva)
    print(f"epoch={epoch} val_acc={val_acc}")
    if val_acc > best_val:
        best_val = val_acc
        best_epoch = epoch
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
print(f"best_epoch={best_epoch}")
test_acc = accuracy(model, Xte, yte)
print(f"test_acc={test_acc}")
