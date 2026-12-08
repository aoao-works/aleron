import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)

unlabeled_np = np.loadtxt("unlabeled.csv", delimiter=",", skiprows=1, ndmin=2)
train_np = np.loadtxt("train.csv", delimiter=",", skiprows=1, ndmin=2)
val_np = np.loadtxt("val.csv", delimiter=",", skiprows=1, ndmin=2)
test_np = np.loadtxt("test.csv", delimiter=",", skiprows=1, ndmin=2)

unlabeled = torch.tensor(unlabeled_np[:, 0:20], dtype=torch.float32)
x_train = torch.tensor(train_np[:, 0:20], dtype=torch.float32)
y_train = torch.tensor(train_np[:, 20], dtype=torch.long)
x_val = torch.tensor(val_np[:, 0:20], dtype=torch.float32)
y_val = torch.tensor(val_np[:, 20], dtype=torch.long)
x_test = torch.tensor(test_np[:, 0:20], dtype=torch.float32)
y_test = torch.tensor(test_np[:, 20], dtype=torch.long)

mean = unlabeled.mean(dim=0)
std = unlabeled.std(dim=0)
unlabeled = (unlabeled - mean) / std
x_train = (x_train - mean) / std
x_val = (x_val - mean) / std
x_test = (x_test - mean) / std

encoder = nn.Sequential(
    nn.Linear(20, 32),
    nn.ReLU(),
    nn.Linear(32, 8),
)
decoder = nn.Sequential(
    nn.Linear(8, 32),
    nn.ReLU(),
    nn.Linear(32, 20),
)

# Pretraining: autoencoder reconstruction on the unlabeled data.
params = list(encoder.parameters()) + list(decoder.parameters())
optimizer = torch.optim.Adam(params, lr=0.005)
loss_fn = nn.MSELoss()
n_unlabeled = unlabeled.shape[0]

for epoch in range(15):
    order = torch.randperm(n_unlabeled)
    for start in range(0, n_unlabeled, 100):
        idx = order[start:start + 100]
        batch = unlabeled[idx]
        optimizer.zero_grad()
        recon = decoder(encoder(batch))
        loss = loss_fn(recon, batch)
        loss.backward()
        optimizer.step()

with torch.no_grad():
    recon_all = decoder(encoder(unlabeled))
    recon_mse = ((recon_all - unlabeled) ** 2).mean().item()
print(f"recon={recon_mse:.6f}")

# Freeze the encoder: its features are computed once and never change.
with torch.no_grad():
    f_train = encoder(x_train)
    f_val = encoder(x_val)
    f_test = encoder(x_test)

head = nn.Linear(8, 4)
head_optimizer = torch.optim.Adam(head.parameters(), lr=0.01)
ce = nn.CrossEntropyLoss()

best_val_acc = -1.0
best_epoch = 0
test_acc_at_best = 0.0
wait = 0
n_train = f_train.shape[0]

for epoch in range(1, 61):
    order = torch.randperm(n_train)
    for start in range(0, n_train, 20):
        idx = order[start:start + 20]
        head_optimizer.zero_grad()
        loss = ce(head(f_train[idx]), y_train[idx])
        loss.backward()
        head_optimizer.step()

    with torch.no_grad():
        val_pred = head(f_val).argmax(dim=1)
        val_acc = (val_pred == y_val).float().mean().item()
        test_pred = head(f_test).argmax(dim=1)
        test_acc = (test_pred == y_test).float().mean().item()

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_epoch = epoch
        test_acc_at_best = test_acc
        wait = 0
    else:
        wait += 1
        if wait >= 5:
            break

print(f"best_epoch={best_epoch}")
print(f"best_val_acc={best_val_acc:.4f}")
print(f"test_acc={test_acc_at_best:.4f}")
