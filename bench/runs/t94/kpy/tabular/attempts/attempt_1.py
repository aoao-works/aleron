import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)

train = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)

X_train = train[:, :8]
y_train = train[:, 8].astype(np.int64)
X_test = test[:, :8]
y_test = test[:, 8].astype(np.int64)

mu = X_train.mean(axis=0)
sigma = X_train.std(axis=0)
X_train = (X_train - mu) / sigma
X_test = (X_test - mu) / sigma

Xtr = torch.tensor(X_train, dtype=torch.float32)
ytr = torch.tensor(y_train, dtype=torch.long)
Xte = torch.tensor(X_test, dtype=torch.float32)
yte = torch.tensor(y_test, dtype=torch.long)

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

n = Xtr.shape[0]
for epoch in range(30):
    order = torch.randperm(n)
    loss_total = 0.0
    num_batches = 0
    for start in range(0, n, 32):
        idx = order[start:start + 32]
        xb = Xtr[idx]
        yb = ytr[idx]
        opt.zero_grad()
        out = model(xb)
        loss = loss_fn(out, yb)
        loss.backward()
        opt.step()
        loss_total = loss_total + loss.item()
        num_batches = num_batches + 1
    epoch_loss = loss_total / num_batches
    print(f"epoch={epoch} loss={epoch_loss}")

with torch.no_grad():
    pred = model(Xte).argmax(dim=1)
test_acc = (pred == yte).float().mean().item()
print(f"test_acc={test_acc}")
