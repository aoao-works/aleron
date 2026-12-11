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
mse = nn.MSELoss()

# Phase 1: reconstruction pretraining of encoder and decoder
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.01)
for step in range(500):
    opt.zero_grad()
    loss = mse(decoder(encoder(X)), X)
    loss.backward()
    opt.step()

with torch.no_grad():
    recon = mse(decoder(encoder(X)), X).item()
print(f"recon={recon}")

# Phase 2: freeze the encoder and train only a classification head
for p in encoder.parameters():
    p.requires_grad_(False)
with torch.no_grad():
    feats = encoder(X)

head = nn.Linear(4, 3)
head_opt = torch.optim.Adam(head.parameters(), lr=0.05)
ce = nn.CrossEntropyLoss()
for step in range(300):
    head_opt.zero_grad()
    loss = ce(head(feats), y)
    loss.backward()
    head_opt.step()

with torch.no_grad():
    pred = head(encoder(X)).argmax(dim=1)
    acc = (pred == y).float().mean().item()
print(f"acc={acc}")
