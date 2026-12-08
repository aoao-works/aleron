import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    X = data[:, :8]
    y = data[:, 8].astype(np.int64)
    return X, y


torch.manual_seed(0)
Xtr, ytr = load("train.csv")
Xte, yte = load("test.csv")

mean = Xtr.mean(axis=0)
std = Xtr.std(axis=0)
std[std == 0] = 1.0
Xtr = (Xtr - mean) / std
Xte = (Xte - mean) / std

Xtr = torch.tensor(Xtr, dtype=torch.float32)
ytr = torch.tensor(ytr)
Xte = torch.tensor(Xte, dtype=torch.float32)
yte = torch.tensor(yte)

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

n = Xtr.shape[0]
for epoch in range(30):
    model.train()
    perm = torch.randperm(n)
    losses = []
    for i in range(0, n, 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()
        losses.append(loss.item())
    print(f"epoch={epoch} loss={sum(losses) / len(losses):.6f}")

model.eval()
with torch.no_grad():
    pred = model(Xte).argmax(dim=1)
acc = (pred == yte).float().mean().item()
print(f"test_acc={acc:.4f}")
