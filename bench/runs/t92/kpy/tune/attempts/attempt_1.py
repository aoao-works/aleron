import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

MAX_EPOCHS = 40
BATCH_SIZE = 32
N_VAL = 120


def load_csv(path):
    raw = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)  # cols=11
    data = torch.from_numpy(raw)
    features = data[:, :10]
    labels = data[:, 10].long()
    return features, labels


def make_model():
    return nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))


def accuracy(model, features, labels):
    with torch.no_grad():
        logits = model(features)
        predictions = logits.argmax(dim=1)
        correct = (predictions == labels).float()
        return correct.mean().item()


def train_one_epoch(model, optimizer, features, labels):
    n = features.shape[0]
    order = torch.randperm(n)
    for start in range(0, n, BATCH_SIZE):
        idx = order[start:start + BATCH_SIZE]
        optimizer.zero_grad()
        loss = F.cross_entropy(model(features[idx]), labels[idx])
        loss.backward()
        optimizer.step()


def best_epoch_for(lr, train_x, train_y, val_x, val_y):
    torch.manual_seed(1)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_acc = -1.0
    best_ep = 1
    for epoch in range(1, MAX_EPOCHS + 1):
        train_one_epoch(model, optimizer, train_x, train_y)
        acc = accuracy(model, val_x, val_y)
        if acc > best_acc:
            best_acc = acc
            best_ep = epoch
    return best_acc, best_ep


def train_final(lr, epochs, features, labels):
    torch.manual_seed(2)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        train_one_epoch(model, optimizer, features, labels)
    return model


train_x, train_y = load_csv("train.csv")
test_x, test_y = load_csv("test.csv")

mean = train_x.mean(dim=0)
std = train_x.std(dim=0)
train_x = (train_x - mean) / std
test_x = (test_x - mean) / std

fit_x = train_x[:-N_VAL]
fit_y = train_y[:-N_VAL]
val_x = train_x[-N_VAL:]
val_y = train_y[-N_VAL:]

best_acc = -1.0
best_lr = 0.03
best_epochs = 1

acc_a, ep_a = best_epoch_for(0.03, fit_x, fit_y, val_x, val_y)
if acc_a > best_acc:
    best_acc = acc_a
    best_lr = 0.03
    best_epochs = ep_a

acc_b, ep_b = best_epoch_for(0.003, fit_x, fit_y, val_x, val_y)
if acc_b > best_acc:
    best_acc = acc_b
    best_lr = 0.003
    best_epochs = ep_b

final_model = train_final(best_lr, best_epochs, train_x, train_y)
test_acc = accuracy(final_model, test_x, test_y)

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc}")
