import numpy as np
import torch
import torch.nn as nn

train = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1)

X_train = torch.tensor(train[:, :64], dtype=torch.float32).reshape(-1, 1, 8, 8)
y_train = torch.tensor(train[:, 64], dtype=torch.long)
X_test = torch.tensor(test[:, :64], dtype=torch.float32).reshape(-1, 1, 8, 8)
y_test = torch.tensor(test[:, 64], dtype=torch.long)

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

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

n_train = X_train.shape[0]
batch_size = 64

for epoch in range(15):
    model.train()
    perm = torch.randperm(n_train)
    for start in range(0, n_train, batch_size):
        idx = perm[start:start + batch_size]
        optimizer.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    preds = model(X_test).argmax(dim=1)
    acc = (preds == y_test).float().mean().item()

print(f"test_acc={acc}")
