import numpy as np
import torch
from torch import nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    x = data[:, :10]
    y = data[:, 10].astype(np.int64)
    return x, y


train_x_np, train_y_np = load("train.csv")
test_x_np, test_y_np = load("test.csv")

mean = train_x_np.mean(axis=0)
std = train_x_np.std(axis=0)
train_x_np = (train_x_np - mean) / std
test_x_np = (test_x_np - mean) / std

train_x = torch.from_numpy(train_x_np).float()
train_y = torch.from_numpy(train_y_np)
test_x = torch.from_numpy(test_x_np).float()
test_y = torch.from_numpy(test_y_np)

n_rows = train_x.shape[0]
torch.manual_seed(0)
# Shuffle the training rows once; fold f is then the contiguous block of 120 rows starting at f * 120.
shuffle_idx = torch.randperm(n_rows)
train_x = train_x[shuffle_idx]
train_y = train_y[shuffle_idx]


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1)
    return (pred == y).float().mean().item()


def train_one_epoch(model, opt, loss_fn, x, y):
    model.train()
    n = x.shape[0]
    order = torch.randperm(n)
    for start in range(0, n, 32):
        idx = order[start:start + 32]
        opt.zero_grad()
        loss = loss_fn(model(x[idx]), y[idx])
        loss.backward()
        opt.step()


def train_for(x, y, lr, epochs, seed):
    torch.manual_seed(seed)
    loss_fn = nn.CrossEntropyLoss()
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        train_one_epoch(model, opt, loss_fn, x, y)
    return model


# Choose lr and epochs by 5-fold cross-validated accuracy on the training rows.
best_score = -1.0
best_lr = 0.0
best_epochs = 0
for lr in [0.03, 0.003]:
    for epochs in range(1, 41):
        total = 0.0
        for fold in range(5):
            start = fold * 120
            fit_x = torch.cat([train_x[:start], train_x[start + 120:]])
            fit_y = torch.cat([train_y[:start], train_y[start + 120:]])
            val_x = train_x[start:start + 120]
            val_y = train_y[start:start + 120]
            fold_model = train_for(fit_x, fit_y, lr, epochs, fold)
            total = total + accuracy(fold_model, val_x, val_y)
        score = total / 5.0
        if score > best_score:
            best_score = score
            best_lr = lr
            best_epochs = epochs

# Retrain on all training rows with the chosen settings and score on the test set.
final_model = train_for(train_x, train_y, best_lr, best_epochs, 0)
test_acc = accuracy(final_model, test_x, test_y)

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc:.4f}")
