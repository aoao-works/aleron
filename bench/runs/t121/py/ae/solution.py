import torch
import torch.nn as nn

gz = torch.Generator().manual_seed(0)
Z = torch.randn(512, 4, generator=gz)
ga = torch.Generator().manual_seed(1)
A = torch.randn(4, 32, generator=ga)
X = torch.tanh(Z @ A)
gc = torch.Generator().manual_seed(2)
C = torch.randn(4, 3, generator=gc)
y = (Z @ C).argmax(dim=1)

torch.manual_seed(3)
encoder = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
decoder = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 32))

# Phase 1: autoencoder pretraining
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.01)
mse = nn.MSELoss()
for step in range(500):
    opt.zero_grad()
    loss = mse(decoder(encoder(X)), X)
    loss.backward()
    opt.step()

with torch.no_grad():
    recon = mse(decoder(encoder(X)), X).item()
print(f"recon={recon}")

# Phase 2: classification head on the frozen encoder
for p in encoder.parameters():
    p.requires_grad_(False)
with torch.no_grad():
    H = encoder(X)

torch.manual_seed(4)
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
