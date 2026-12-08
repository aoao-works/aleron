import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)

unl_np = np.loadtxt("unlabeled.csv", delimiter=",", skiprows=1, ndmin=2)  # cols=20
tr_np = np.loadtxt("train.csv", delimiter=",", skiprows=1, ndmin=2)  # cols=21
va_np = np.loadtxt("val.csv", delimiter=",", skiprows=1, ndmin=2)  # cols=21
te_np = np.loadtxt("test.csv", delimiter=",", skiprows=1, ndmin=2)  # cols=21

# Standardize with the statistics of the unlabeled set.
mu = unl_np.mean(axis=0)
sd = unl_np.std(axis=0)

X_unl = torch.tensor((unl_np - mu) / sd, dtype=torch.float32)
X_tr = torch.tensor((tr_np[:, :20] - mu) / sd, dtype=torch.float32)
X_va = torch.tensor((va_np[:, :20] - mu) / sd, dtype=torch.float32)
X_te = torch.tensor((te_np[:, :20] - mu) / sd, dtype=torch.float32)
y_tr = torch.tensor(tr_np[:, 20].astype(np.int64))
y_va = torch.tensor(va_np[:, 20].astype(np.int64))
y_te = torch.tensor(te_np[:, 20].astype(np.int64))

# Autoencoder pretraining on the unlabeled data.
encoder = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 8))
decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 20))
ae_params = list(encoder.parameters()) + list(decoder.parameters())
ae_opt = torch.optim.Adam(ae_params, lr=0.005)
mse = nn.MSELoss()
n_unl = X_unl.shape[0]
for epoch in range(15):
    perm = torch.randperm(n_unl)
    for start in range(0, n_unl, 100):
        xb = X_unl[perm[start:start + 100]]
        loss = mse(decoder(encoder(xb)), xb)
        ae_opt.zero_grad()
        loss.backward()
        ae_opt.step()

with torch.no_grad():
    recon = mse(decoder(encoder(X_unl)), X_unl).item()
print("recon=%.6f" % recon)

# Freeze the encoder and compute its features once.
for p in encoder.parameters():
    p.requires_grad_(False)
with torch.no_grad():
    F_tr = encoder(X_tr)
    F_va = encoder(X_va)
    F_te = encoder(X_te)

# Classifier head on top of the frozen encoder.
head = nn.Linear(8, 4)
head_opt = torch.optim.Adam(head.parameters(), lr=0.01)
ce = nn.CrossEntropyLoss()
n_tr = F_tr.shape[0]
best_val = -1.0
best_epoch = 0
best_test = 0.0
stale = 0
for epoch in range(1, 61):
    perm = torch.randperm(n_tr)
    for start in range(0, n_tr, 20):
        idx = perm[start:start + 20]
        loss = ce(head(F_tr[idx]), y_tr[idx])
        head_opt.zero_grad()
        loss.backward()
        head_opt.step()
    with torch.no_grad():
        val_acc = (head(F_va).argmax(dim=1) == y_va).float().mean().item()
        test_acc = (head(F_te).argmax(dim=1) == y_te).float().mean().item()
    if val_acc > best_val:
        best_val = val_acc
        best_epoch = epoch
        best_test = test_acc
        stale = 0
    else:
        stale += 1
        if stale >= 5:
            break

print("best_epoch=%d" % best_epoch)
print("best_val_acc=%.4f" % best_val)
print("test_acc=%.4f" % best_test)
