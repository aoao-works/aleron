import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    X = data[:, :64].reshape(-1, 1, 8, 8)
    y = data[:, 64].astype(np.int64)
    return torch.tensor(X), torch.tensor(y)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.fc = nn.Linear(16 * 2 * 2, 4)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.flatten(1)
        return self.fc(x)


torch.manual_seed(0)

X_train, y_train = load("train.csv")
X_test, y_test = load("test.csv")

model = Net()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

n = X_train.shape[0]
batch_size = 64
epochs = 15

for epoch in range(epochs):
    perm = torch.randperm(n)
    for start in range(0, n, batch_size):
        idx = perm[start:start + batch_size]
        xb = X_train[idx]
        yb = y_train[idx]
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()

with torch.no_grad():
    logits = model(X_test)
    pred = logits.argmax(dim=1)
    acc = (pred == y_test).float().mean().item()

print(f"test_acc={acc}")
