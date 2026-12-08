import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
tr = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
te = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.int64)
xtr, ytr = torch.tensor(tr[:, :16]), torch.tensor(tr[:, 16])
xte, yte = torch.tensor(te[:, :16]), torch.tensor(te[:, 16])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.fc = nn.Linear(16, 3)

    def forward(self, x):
        return self.fc(self.emb(x).mean(1))


model = Net()
opt = torch.optim.Adam(model.parameters(), lr=0.02)
for e in range(20):
    perm = torch.randperm(len(xtr))
    for i in range(0, len(xtr), 50):
        idx = perm[i:i + 50]
        loss = nn.functional.cross_entropy(model(xtr[idx]), ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    print(f"test_acc={(model(xte).argmax(1) == yte).float().mean().item():.4f}")
