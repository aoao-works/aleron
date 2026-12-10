import torch
import torch.nn as nn

torch.manual_seed(0)
Z = torch.randn(512, 4)
A = torch.randn(4, 32)
X = torch.tanh(Z @ A)
C = torch.randn(4, 3)
y = (Z @ C).argmax(dim=1)

torch.manual_seed(1)
encoder = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
decoder = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 32))

# Phase 1: autoencoder reconstruction
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.01)
mse = nn.MSELoss()
for step in range(500):
    opt.zero_grad()
    loss = mse(decoder(encoder(X)), X)
    loss.backward()
    opt.step()

with torch.no_grad():
    recon = mse(decoder(encoder(X)), X).item()
print(f"recon={recon:.6f}")

# Phase 2: freeze the encoder, train only a classification head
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
    pred = head(encoder(X)).argmax(dim=1)
    acc = (pred == y).float().mean().item()
print(f"acc={acc:.4f}")
