import numpy as np
import torch
from torch import nn

torch.manual_seed(0)

train = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1)

p = np.random.default_rng(0).permutation(len(train))
k = int(0.8 * len(train))
tr = train[p[:k]]
va = train[p[k:]]

x_tr = tr[:, :8]
y_tr = tr[:, 8].astype(np.int64)
x_va = va[:, :8]
y_va = va[:, 8].astype(np.int64)
x_test = test[:, :8]
y_test = test[:, 8].astype(np.int64)

mean = x_tr.mean(axis=0)
std = x_tr.std(axis=0)
x_tr = (x_tr - mean) / std
x_va = (x_va - mean) / std
x_test = (x_test - mean) / std

xt = torch.tensor(x_tr, dtype=torch.float32)
yt = torch.tensor(y_tr, dtype=torch.long)
xv = torch.tensor(x_va, dtype=torch.float32)
yv = torch.tensor(y_va, dtype=torch.long)
xs = torch.tensor(x_test, dtype=torch.float32)
ys = torch.tensor(y_test, dtype=torch.long)

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

n = xt.shape[0]
best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0

for epoch in range(50):
    model.train()
    perm = torch.randperm(n)
    for i in range(0, n, 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(xt[idx]), yt[idx])
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        acc = (model(xv).argmax(dim=1) == yv).float().mean().item()

    if acc > best_acc:
        best_acc = acc
        best_epoch = epoch
        best_state = {kk: v.clone() for kk, v in model.state_dict().items()}
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= 5:
            break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    test_acc = (model(xs).argmax(dim=1) == ys).float().mean().item()

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
