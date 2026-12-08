import numpy as np
import torch
import torch.nn as nn

train = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)
x, y = torch.tensor(train[:, :8]), torch.tensor(train[:, 8]).long()
x_test, y_test = torch.tensor(test[:, :8]), torch.tensor(test[:, 8]).long()
mean, std = x.mean(dim=0), x.std(dim=0)
x, x_test = (x - mean) / std, (x_test - mean) / std

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
best, bad = 0.0, 0
for epoch in range(50):
    perm = torch.randperm(len(x))
    for i in range(0, len(x), 32):
        idx = perm[i:i + 32]
        loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (model(x).argmax(1) == y).float().mean().item()
    if acc > best:
        best, bad = acc, 0
    else:
        bad += 1
        if bad == 5:
            break

with torch.no_grad():
    print("test_acc", (model(x_test).argmax(1) == y_test).float().mean().item())
