import numpy as np
import torch
import torch.nn as nn

tr = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
te = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)

X_tr_np = tr[:, :8]
y_tr = torch.tensor(tr[:, 8].astype(np.int64), dtype=torch.long)
X_te_np = te[:, :8]
y_te = torch.tensor(te[:, 8].astype(np.int64), dtype=torch.long)

mu = X_tr_np.mean(axis=0)
sd = X_tr_np.std(axis=0)
sd = np.where(sd > 0, sd, 1.0)

X_tr = torch.tensor((X_tr_np - mu) / sd, dtype=torch.float32)
X_te = torch.tensor((X_te_np - mu) / sd, dtype=torch.float32)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

n = len(X_tr)
for epoch in range(30):
    perm = torch.randperm(n)
    batch_losses = []
    for i in range(0, n, 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(X_tr[idx]), y_tr[idx])
        loss.backward()
        opt.step()
        batch_losses.append(loss.item())
    print(f"epoch={epoch} loss={sum(batch_losses) / len(batch_losses):.6f}")

with torch.no_grad():
    pred = model(X_te).argmax(dim=1)
    test_acc = (pred == y_te).float().mean().item()
print(f"test_acc={test_acc:.4f}")
