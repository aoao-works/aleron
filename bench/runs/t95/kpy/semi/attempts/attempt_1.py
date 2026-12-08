import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = nn.Linear(20, 32)
        self.e2 = nn.Linear(32, 8)
        self.d1 = nn.Linear(8, 32)
        self.d2 = nn.Linear(32, 20)

    def encode(self, x):
        return self.e2(F.relu(self.e1(x)))

    def forward(self, x):
        return self.d2(F.relu(self.d1(self.encode(x))))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 4)

    def forward(self, z):
        return self.fc(z)


try:
    unlabeled_np = np.loadtxt("unlabeled.csv", delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
except OSError:
    print("error: cannot read unlabeled.csv")
    raise SystemExit(0)
try:
    train_np = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
except OSError:
    print("error: cannot read train.csv")
    raise SystemExit(0)
try:
    val_np = np.loadtxt("val.csv", delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
except OSError:
    print("error: cannot read val.csv")
    raise SystemExit(0)
try:
    test_np = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
except OSError:
    print("error: cannot read test.csv")
    raise SystemExit(0)

unlabeled_x = torch.tensor(unlabeled_np[:, 0:20])
mean = unlabeled_x.mean(dim=0)
std = unlabeled_x.std(dim=0) + 1e-8

unlabeled_x = (unlabeled_x - mean) / std
train_x = (torch.tensor(train_np[:, 0:20]) - mean) / std
val_x = (torch.tensor(val_np[:, 0:20]) - mean) / std
test_x = (torch.tensor(test_np[:, 0:20]) - mean) / std
train_y = torch.tensor(train_np[:, 20]).long()
val_y = torch.tensor(val_np[:, 20]).long()
test_y = torch.tensor(test_np[:, 20]).long()

# Pretraining: reconstruct the unlabeled data, minibatches of 100, reshuffled each epoch.
ae = AE()
opt = torch.optim.Adam(ae.parameters(), lr=0.005)
n_unlabeled = unlabeled_x.shape[0]
for epoch in range(15):
    order = torch.randperm(n_unlabeled)
    for start in range(0, n_unlabeled, 100):
        idx = order[start:start + 100]
        xb = unlabeled_x[idx]
        loss = F.mse_loss(ae(xb), xb)
        opt.zero_grad()
        loss.backward()
        opt.step()

with torch.no_grad():
    recon = F.mse_loss(ae(unlabeled_x), unlabeled_x).item()
print("recon=" + str(recon))

# Classifier: the encoder stays frozen; only the head is optimized.
head = Head()
head_opt = torch.optim.Adam(head.parameters(), lr=0.01)

with torch.no_grad():
    train_feat = ae.encode(train_x)
    val_feat = ae.encode(val_x)
    test_feat = ae.encode(test_x)

n_train = train_feat.shape[0]
best = -1.0
best_epoch = 0
best_test = 0.0
bad = 0
for e in range(1, 61):
    order = torch.randperm(n_train)
    for start in range(0, n_train, 20):
        idx = order[start:start + 20]
        loss = F.cross_entropy(head(train_feat[idx]), train_y[idx])
        head_opt.zero_grad()
        loss.backward()
        head_opt.step()
    with torch.no_grad():
        val_acc = (head(val_feat).argmax(dim=1) == val_y).float().mean().item()
        if val_acc > best:
            best = val_acc
            best_epoch = e
            best_test = (head(test_feat).argmax(dim=1) == test_y).float().mean().item()
            bad = 0
        else:
            bad = bad + 1
            if bad >= 5:
                break

print("best_epoch=" + str(best_epoch))
print("best_val_acc=" + str(best))
print("test_acc=" + str(best_test))
