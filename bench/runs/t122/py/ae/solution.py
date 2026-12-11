import torch
import torch.nn as nn

g = torch.Generator().manual_seed(0)
Z = torch.randn(512, 4, generator=g)
A = torch.randn(4, 32, generator=g)
X = torch.tanh(Z @ A)
C = torch.randn(4, 3, generator=g)
y = torch.argmax(Z @ C, dim=1)

torch.manual_seed(1)
encoder = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
decoder = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 32))

# Phase 1: reconstruction pretraining of encoder + decoder.
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.01)
mse_fn = nn.MSELoss()
for step in range(500):
    opt.zero_grad()
    loss = mse_fn(decoder(encoder(X)), X)
    loss.backward()
    opt.step()

with torch.no_grad():
    recon = mse_fn(decoder(encoder(X)), X).item()
print(f"recon={recon}")

# Phase 2: train only a classification head on the frozen encoder.
for p in encoder.parameters():
    p.requires_grad_(False)
with torch.no_grad():
    H = encoder(X)

torch.manual_seed(2)
head = nn.Linear(4, 3)
opt2 = torch.optim.Adam(head.parameters(), lr=0.05)
loss_fn = nn.CrossEntropyLoss()
for step in range(300):
    opt2.zero_grad()
    loss = loss_fn(head(H), y)
    loss.backward()
    opt2.step()

with torch.no_grad():
    pred = head(H).argmax(dim=1)
    acc = (pred == y).float().mean().item()
print(f"acc={acc}")
