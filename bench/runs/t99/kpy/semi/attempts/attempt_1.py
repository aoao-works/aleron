import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)

unlabeled = np.loadtxt("unlabeled.csv", delimiter=",", skiprows=1)  # cols=20
train = np.loadtxt("train.csv", delimiter=",", skiprows=1)  # cols=21
val = np.loadtxt("val.csv", delimiter=",", skiprows=1)  # cols=21
test = np.loadtxt("test.csv", delimiter=",", skiprows=1)  # cols=21

mean = unlabeled.mean(axis=0)
std = unlabeled.std(axis=0)

U = torch.tensor((unlabeled - mean) / std, dtype=torch.float32)
X_train = torch.tensor((train[:, :20] - mean) / std, dtype=torch.float32)
y_train = torch.tensor(train[:, 20], dtype=torch.long)
X_val = torch.tensor((val[:, :20] - mean) / std, dtype=torch.float32)
y_val = torch.tensor(val[:, 20], dtype=torch.long)
X_test = torch.tensor((test[:, :20] - mean) / std, dtype=torch.float32)
y_test = torch.tensor(test[:, 20], dtype=torch.long)

encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))

mse = nn.MSELoss()
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.005)

for epoch in range(15):
    perm = torch.randperm(2000)
    for i in range(0, 2000, 100):
        idx = perm[i:i + 100]
        xb = U[idx]
        opt.zero_grad()
        loss = mse(decoder(encoder(xb)), xb)
        loss.backward()
        opt.step()

with torch.no_grad():
    recon = mse(decoder(encoder(U)), U).item()
print(f"recon={recon}")

for p in encoder.parameters():
    p.requires_grad_(False)

with torch.no_grad():
    Z_train = encoder(X_train)
    Z_val = encoder(X_val)
    Z_test = encoder(X_test)

head = nn.Linear(8, 4)
ce = nn.CrossEntropyLoss()
opt2 = torch.optim.Adam(head.parameters(), lr=0.01)

best_val = -1.0
best_epoch = 0
best_test = 0.0
bad = 0

for epoch in range(1, 61):
    perm = torch.randperm(100)
    for i in range(0, 100, 20):
        idx = perm[i:i + 20]
        opt2.zero_grad()
        loss = ce(head(Z_train[idx]), y_train[idx])
        loss.backward()
        opt2.step()
    with torch.no_grad():
        val_acc = (head(Z_val).argmax(dim=1) == y_val).float().mean().item()
        test_acc = (head(Z_test).argmax(dim=1) == y_test).float().mean().item()
    if val_acc > best_val:
        best_val = val_acc
        best_epoch = epoch
        best_test = test_acc
        bad = 0
    else:
        bad += 1
        if bad >= 5:
            break

print(f"best_epoch={best_epoch}")
print(f"best_val_acc={best_val}")
print(f"test_acc={best_test}")
