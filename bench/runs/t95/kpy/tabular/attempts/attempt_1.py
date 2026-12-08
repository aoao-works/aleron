import numpy as np
import torch
import torch.nn as nn

train_data = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test_data = np.loadtxt("test.csv", delimiter=",", skiprows=1)

x_train = torch.tensor(train_data[:, :8], dtype=torch.float32)
y_train = torch.tensor(train_data[:, 8], dtype=torch.long)
x_test = torch.tensor(test_data[:, :8], dtype=torch.float32)
y_test = torch.tensor(test_data[:, 8], dtype=torch.long)

train_mean = x_train.mean(dim=0)
train_std = x_train.std(dim=0)
x_train = (x_train - train_mean) / train_std
x_test = (x_test - train_mean) / train_std

model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 3),
)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

n_train = x_train.shape[0]
batch_size = 32
epochs = 30

for epoch in range(epochs):
    order = torch.randperm(n_train)
    epoch_loss_sum = 0.0
    n_batches = 0
    for start in range(0, n_train, batch_size):
        idx = order[start:start + batch_size]
        xb = x_train[idx]
        yb = y_train[idx]
        optimizer.zero_grad()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()
        epoch_loss_sum = epoch_loss_sum + loss.item()
        n_batches = n_batches + 1
    epoch_loss = epoch_loss_sum / n_batches
    print(f"epoch={epoch} loss={epoch_loss:.6f}")

model.eval()
with torch.no_grad():
    test_logits = model(x_test)
    test_pred = test_logits.argmax(dim=1)
    test_acc = (test_pred == y_test).float().mean().item()
print(f"test_acc={test_acc:.4f}")
