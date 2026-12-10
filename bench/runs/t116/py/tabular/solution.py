import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)

train = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)

X_tr = train[:, :8]
y_tr = train[:, 8].astype(np.int64)
X_te = test[:, :8]
y_te = test[:, 8].astype(np.int64)

mean = X_tr.mean(axis=0)
std = X_tr.std(axis=0)
std[std == 0] = 1.0
X_tr = (X_tr - mean) / std
X_te = (X_te - mean) / std

Xt = torch.tensor(X_tr, dtype=torch.float32)
yt = torch.tensor(y_tr, dtype=torch.long)
Xe = torch.tensor(X_te, dtype=torch.float32)
ye = torch.tensor(y_te, dtype=torch.long)

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

n = Xt.shape[0]
batch = 32
for e in range(30):
    perm = torch.randperm(n)
    total = 0.0
    count = 0
    for i in range(0, n, batch):
        idx = perm[i:i + batch]
        opt.zero_grad()
        loss = loss_fn(model(Xt[idx]), yt[idx])
        loss.backward()
        opt.step()
        total += loss.item()
        count += 1
    print(f"epoch={e} loss={total / count:.6f}")

model.eval()
with torch.no_grad():
    pred = model(Xe).argmax(dim=1)
acc = (pred == ye).float().mean().item()
print(f"test_acc={acc:.4f}")
