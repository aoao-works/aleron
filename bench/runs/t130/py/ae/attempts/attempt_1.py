import torch
import torch.nn as nn

torch.manual_seed(0)
Z = torch.randn(512, 4)
g = torch.Generator().manual_seed(1)
A = torch.randn(4, 32, generator=g)
X = torch.tanh(Z @ A)
C = torch.randn(4, 3, generator=g)
y = (Z @ C).argmax(dim=1)

encoder = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
decoder = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 32))

# Phase 1: autoencoder reconstruction
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.01)
mse_fn = nn.MSELoss()
for _ in range(500):
    opt.zero_grad()
    loss = mse_fn(decoder(encoder(X)), X)
    loss.backward()
    opt.step()

with torch.no_grad():
    recon = mse_fn(decoder(encoder(X)), X).item()
print(f"recon={recon:.6f}")

# Phase 2: frozen encoder, train only the classification head
for p in encoder.parameters():
    p.requires_grad_(False)
head = nn.Linear(4, 3)
opt2 = torch.optim.Adam(head.parameters(), lr=0.05)
loss_fn = nn.CrossEntropyLoss()

with torch.no_grad():
    H = encoder(X)

for _ in range(300):
    opt2.zero_grad()
    loss = loss_fn(head(H), y)
    loss.backward()
    opt2.step()

with torch.no_grad():
    acc = (head(encoder(X)).argmax(dim=1) == y).float().mean().item()
print(f"acc={acc:.6f}")
