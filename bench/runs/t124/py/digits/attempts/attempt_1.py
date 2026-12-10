import numpy as np
import torch
import torch.nn as nn

tr = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
te = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)

X_tr = torch.tensor(tr[:, :64], dtype=torch.float32).reshape(-1, 1, 8, 8)
y_tr = torch.tensor(tr[:, 64].astype(np.int64), dtype=torch.long)
X_te = torch.tensor(te[:, :64], dtype=torch.float32).reshape(-1, 1, 8, 8)
y_te = torch.tensor(te[:, 64].astype(np.int64), dtype=torch.long)

torch.manual_seed(0)
model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(8, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(16 * 2 * 2, 4),
)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

n = len(X_tr)
for epoch in range(15):
    perm = torch.randperm(n)
    for i in range(0, n, 64):
        idx = perm[i:i + 64]
        opt.zero_grad()
        loss = loss_fn(model(X_tr[idx]), y_tr[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    pred = model(X_te).argmax(dim=1)
    test_acc = (pred == y_te).float().mean().item()
print(f"test_acc={test_acc:.4f}")
