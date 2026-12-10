import torch
import torch.nn as nn

torch.manual_seed(0)
Z = torch.randn(512, 4)
torch.manual_seed(1)
A = torch.randn(4, 32)
X = torch.tanh(Z @ A)
torch.manual_seed(2)
C = torch.randn(4, 3)
y = (Z @ C).argmax(dim=1)

# Phase 1: autoencoder pretraining
torch.manual_seed(3)
encoder = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
decoder = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 32))
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.01)
mse_loss = nn.MSELoss()

for step in range(500):
    opt.zero_grad()
    loss = mse_loss(decoder(encoder(X)), X)
    loss.backward()
    opt.step()

with torch.no_grad():
    recon = mse_loss(decoder(encoder(X)), X).item()
print(f"recon={recon}")

# Phase 2: frozen encoder, train only the classification head
for p in encoder.parameters():
    p.requires_grad_(False)
with torch.no_grad():
    H = encoder(X)

torch.manual_seed(4)
head = nn.Linear(4, 3)
opt2 = torch.optim.Adam(head.parameters(), lr=0.05)
ce = nn.CrossEntropyLoss()

for step in range(300):
    opt2.zero_grad()
    loss = ce(head(H), y)
    loss.backward()
    opt2.step()

with torch.no_grad():
    acc = (head(H).argmax(dim=1) == y).float().mean().item()
print(f"acc={acc}")
