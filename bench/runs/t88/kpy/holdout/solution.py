import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
gen = torch.Generator().manual_seed(0)

# Load both files: 8 feature columns f0..f7, then the integer label.
train_np = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
test_np = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)

x_all = torch.tensor(train_np[:, 0:8])
y_all = torch.tensor(train_np[:, 8]).long()
x_test_raw = torch.tensor(test_np[:, 0:8])
y_test = torch.tensor(test_np[:, 8]).long()

# No validation file is given: hold out 20% of train.csv (seeded) for early stopping.
perm = torch.randperm(x_all.shape[0], generator=gen)
n_val = 160
val_idx = perm[:n_val]
tr_idx = perm[n_val:]

x_tr_raw = x_all[tr_idx]
y_tr = y_all[tr_idx]
x_val_raw = x_all[val_idx]
y_val = y_all[val_idx]

# Standardize every feature with statistics from the training part only.
mean = x_tr_raw.mean(dim=0)
std = x_tr_raw.std(dim=0)
x_tr = (x_tr_raw - mean) / std
x_val = (x_val_raw - mean) / std
x_test = (x_test_raw - mean) / std

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

n_tr = x_tr.shape[0]
best_acc = -1.0
best_epoch = 0
best_state = {k: v.clone() for k, v in model.state_dict().items()}
bad_epochs = 0

for epoch in range(50):
    # Minibatches of 32, reshuffled every epoch.
    order = torch.randperm(n_tr, generator=gen)
    for start in range(0, n_tr, 32):
        idx = order[start:start + 32]
        opt.zero_grad()
        loss = loss_fn(model(x_tr[idx]), y_tr[idx])
        loss.backward()
        opt.step()

    with torch.no_grad():
        val_acc = (model(x_val).argmax(dim=1) == y_val).float().mean().item()

    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= 5:
            break

model.load_state_dict(best_state)
with torch.no_grad():
    test_acc = (model(x_test).argmax(dim=1) == y_test).float().mean().item()

print(f"best_epoch={best_epoch}")
print(f"test_acc={test_acc}")
