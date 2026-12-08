import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

train_np = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
test_np = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)

X_train = torch.tensor(train_np[:, :16]).long()
y_train = torch.tensor(train_np[:, 16]).long()
X_test = torch.tensor(test_np[:, :16]).long()
y_test = torch.tensor(test_np[:, 16]).long()


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.fc = nn.Linear(16, 3)

    def forward(self, x):
        h = self.emb(x).mean(dim=1)
        return self.fc(h)


torch.manual_seed(0)
model = Model()
opt = torch.optim.Adam(model.parameters(), lr=0.02)
n = X_train.shape[0]

for epoch in range(20):
    perm = torch.randperm(n)
    for i in range(0, n, 50):
        idx = perm[i:i + 50]
        opt.zero_grad()
        loss = F.cross_entropy(model(X_train[idx]), y_train[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    pred = model(X_test).argmax(dim=1)
    acc = (pred == y_test).float().mean().item()

print(f"test_acc={acc}")
