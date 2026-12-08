import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
tr = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
te = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)
xtr, ytr = torch.tensor(tr[:, :64]).reshape(-1, 1, 8, 8), torch.tensor(tr[:, 64]).long()
xte, yte = torch.tensor(te[:, :64]).reshape(-1, 1, 8, 8), torch.tensor(te[:, 64]).long()

model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                      nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                      nn.Flatten(), nn.Linear(16 * 2 * 2, 4))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for e in range(15):
    perm = torch.randperm(len(xtr))
    for i in range(0, len(xtr), 64):
        idx = perm[i:i + 64]
        loss = nn.functional.cross_entropy(model(xtr[idx]), ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    print(f"test_acc={(model(xte).argmax(1) == yte).float().mean().item():.4f}")
