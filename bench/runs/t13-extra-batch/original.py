import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
tr = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
te = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)
xtr, ytr = torch.tensor(tr[:, :8]), torch.tensor(tr[:, 8]).long()
xte, yte = torch.tensor(te[:, :8]), torch.tensor(te[:, 8]).long()
mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
xtr, xte = (xtr - mu) / sd, (xte - mu) / sd

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
for e in range(30):
    perm = torch.randperm(len(xtr))
    losses = []
    for i in range(0, len(xtr) + 32, 32):
        idx = perm[i:i + 32]
        loss = loss_fn(model(xtr[idx]), ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    print(f"epoch={e} loss={sum(losses) / len(losses):.4f}")
with torch.no_grad():
    print(f"test_acc={(model(xte).argmax(1) == yte).float().mean().item():.4f}")
