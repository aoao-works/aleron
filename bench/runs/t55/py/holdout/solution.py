import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)


def load(path):
    a = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    X = a[:, :8].astype(np.float32)
    y = a[:, 8].astype(np.int64)
    return X, y


Xtr_np, ytr_np = load("train.csv")
Xte_np, yte_np = load("test.csv")

mu = Xtr_np.mean(axis=0)
sd = Xtr_np.std(axis=0)
sd[sd == 0] = 1.0
Xtr_np = (Xtr_np - mu) / sd
Xte_np = (Xte_np - mu) / sd

Xtr = torch.tensor(Xtr_np, dtype=torch.float32)
ytr = torch.tensor(ytr_np, dtype=torch.long)
Xte = torch.tensor(Xte_np, dtype=torch.float32)
yte = torch.tensor(yte_np, dtype=torch.long)

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()


def accuracy(net, X, y):
    net.eval()
    with torch.no_grad():
        return (net(X).argmax(dim=1) == y).float().mean().item()


n = Xtr.shape[0]
best_acc = -1.0
best_epoch = -1
best_state = None
bad_epochs = 0
patience = 5

for epoch in range(50):
    model.train()
    perm = torch.randperm(n)
    for i in range(0, n, 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()

    # No validation file is given, so the monitored accuracy is the
    # training-set accuracy after each epoch.
    monitored = accuracy(model, Xtr, ytr)
    if monitored > best_acc:
        best_acc = monitored
        best_epoch = epoch
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= patience:
            break

model.load_state_dict(best_state)
test_acc = accuracy(model, Xte, yte)

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc:.4f}")
