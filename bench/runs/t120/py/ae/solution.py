import torch
import torch.nn as nn

torch.manual_seed(0)
Z = torch.randn(512, 4)
A = torch.randn(4, 32)
X = torch.tanh(Z @ A)
C = torch.randn(4, 3)
y = (Z @ C).argmax(dim=1)

encoder = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
decoder = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 32))

# Phase 1: autoencoder pretraining
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.01)
loss_fn = nn.MSELoss()
for _ in range(500):
    opt.zero_grad()
    loss = loss_fn(decoder(encoder(X)), X)
    loss.backward()
    opt.step()

with torch.no_grad():
    recon = loss_fn(decoder(encoder(X)), X).item()
print(f"recon={recon}")

# Phase 2: train only the head on frozen encoder features
with torch.no_grad():
    H = encoder(X)
head = nn.Linear(4, 3)
head_opt = torch.optim.Adam(head.parameters(), lr=0.05)
ce = nn.CrossEntropyLoss()
for _ in range(300):
    head_opt.zero_grad()
    loss = ce(head(H), y)
    loss.backward()
    head_opt.step()

with torch.no_grad():
    acc = (head(H).argmax(dim=1) == y).float().mean().item()
print(f"acc={acc}")
