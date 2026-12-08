import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    x = torch.tensor(data[:, :64]).reshape(-1, 1, 8, 8)
    y = torch.tensor(data[:, 64].astype(np.int64))
    return x, y


xtr, ytr = load("train.csv")
xte, yte = load("test.csv")

model = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(16 * 2 * 2, 4),
)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

bs = 64
n = xtr.shape[0]
for epoch in range(15):
    model.train()
    perm = torch.randperm(n)
    total = 0.0
    for i in range(0, n - bs + 1, bs):
        idx = perm[i:i + bs]
        opt.zero_grad()
        loss = loss_fn(model(xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()
        total += loss.item()
    print(f"epoch {epoch + 1} loss={total / (n // bs):.4f}")

model.eval()
with torch.no_grad():
    acc = (model(xte).argmax(1) == yte).float().mean().item()
print(f"test_acc={acc:.4f}")
