import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)

train = np.genfromtxt("train.csv", delimiter=",", skip_header=1, dtype=np.float64)
test = np.genfromtxt("test.csv", delimiter=",", skip_header=1, dtype=np.float64)

X_train = train[:, :8]
y_train = train[:, 8].astype(np.int64)
X_test = test[:, :8]
y_test = test[:, 8].astype(np.int64)

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1.0
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

Xtr = torch.tensor(X_train, dtype=torch.float32)
ytr = torch.tensor(y_train, dtype=torch.long)
Xte = torch.tensor(X_test, dtype=torch.float32)
yte = torch.tensor(y_test, dtype=torch.long)

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

n = Xtr.shape[0]
batch_size = 32
epochs = 30

for epoch in range(epochs):
    perm = torch.randperm(n)
    batch_losses = []
    for start in range(0, n, batch_size):
        idx = perm[start:start + batch_size]
        xb = Xtr[idx]
        yb = ytr[idx]
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        batch_losses.append(loss.item())
    print(f"epoch={epoch} loss={sum(batch_losses) / len(batch_losses):.6f}")

model.eval()
with torch.no_grad():
    preds = model(Xte).argmax(dim=1)
    acc = (preds == yte).float().mean().item()
print(f"test_acc={acc:.4f}")
