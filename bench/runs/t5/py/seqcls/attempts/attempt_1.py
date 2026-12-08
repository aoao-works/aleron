import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return torch.from_numpy(data[:, :16]), torch.from_numpy(data[:, 16])


Xtr, ytr = load("train.csv")
Xte, yte = load("test.csv")


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.fc = nn.Linear(16, 3)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


model = Model()
opt = torch.optim.Adam(model.parameters(), lr=0.02)
loss_fn = nn.CrossEntropyLoss()
n = Xtr.shape[0]
for epoch in range(20):
    model.train()
    perm = torch.randperm(n)
    total = 0.0
    for i in range(0, n, 50):
        idx = perm[i:i + 50]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    print(f"epoch {epoch + 1} loss={total / n:.4f}")

model.eval()
with torch.no_grad():
    acc = (model(Xte).argmax(dim=1) == yte).float().mean().item()
print(f"test_acc={acc:.4f}")
