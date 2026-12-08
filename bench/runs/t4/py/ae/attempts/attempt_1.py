import torch
import torch.nn as nn

torch.manual_seed(0)

# Data
Z = torch.randn(512, 4)
A = torch.randn(4, 32)
X = torch.tanh(Z @ A)
C = torch.randn(4, 3)
y = torch.argmax(Z @ C, dim=1)

# Autoencoder
encoder = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
decoder = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 32))

# Phase 1: reconstruction
opt1 = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.01)
loss_fn = nn.MSELoss()
for _ in range(500):
    opt1.zero_grad()
    loss = loss_fn(decoder(encoder(X)), X)
    loss.backward()
    opt1.step()

with torch.no_grad():
    recon = loss_fn(decoder(encoder(X)), X).item()
print(f"recon={recon:.6f}")

# Phase 2: classification head on frozen encoder
head = nn.Linear(4, 3)
for p in encoder.parameters():
    p.requires_grad_(False)
with torch.no_grad():
    H = encoder(X)  # fixed features; encoder is frozen
opt2 = torch.optim.Adam(head.parameters(), lr=0.05)
ce = nn.CrossEntropyLoss()
for _ in range(300):
    opt2.zero_grad()
    loss = ce(head(H), y)
    loss.backward()
    opt2.step()

with torch.no_grad():
    preds = head(H).argmax(dim=1)
    acc = (preds == y).float().mean().item()
print(f"acc={acc:.4f}")
