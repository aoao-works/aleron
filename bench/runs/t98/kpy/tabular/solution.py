import numpy as np
import torch

train = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1)

X_train = train[:, :8]
y_train = train[:, 8].astype(np.int64)
X_test = test[:, :8]
y_test = test[:, 8].astype(np.int64)

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

X_tr = torch.tensor(X_train, dtype=torch.float32)
y_tr = torch.tensor(y_train, dtype=torch.long)
X_te = torch.tensor(X_test, dtype=torch.float32)
y_te = torch.tensor(y_test, dtype=torch.long)

model = torch.nn.Sequential(
    torch.nn.Linear(8, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, 3),
)
loss_fn = torch.nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

n_train = X_tr.shape[0]

for epoch in range(30):
    perm = torch.randperm(n_train)
    total = 0.0
    count = 0
    for start in range(0, n_train, 32):
        idx = perm[start:start + 32]
        xb = X_tr[idx]
        yb = y_tr[idx]
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        total += loss.item()
        count += 1
    print(f"epoch={epoch} loss={total / count}")

with torch.no_grad():
    logits = model(X_te)
    pred = logits.argmax(dim=1)
    acc = (pred == y_te).float().mean().item()

print(f"test_acc={acc}")
