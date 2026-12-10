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

torch.manual_seed(3)
encoder = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
decoder = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 32))

# Phase 1: reconstruction pretraining of encoder and decoder jointly.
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

# Phase 2: train only a classification head on the frozen encoder.
with torch.no_grad():
    codes = encoder(X)  # encoder weights are not updated from here on

torch.manual_seed(4)
head = nn.Linear(4, 3)
head_opt = torch.optim.Adam(head.parameters(), lr=0.05)
ce = nn.CrossEntropyLoss()
for step in range(300):
    head_opt.zero_grad()
    loss = ce(head(codes), y)
    loss.backward()
    head_opt.step()

with torch.no_grad():
    pred = head(codes).argmax(dim=1)
    acc = (pred == y).float().mean().item()

print(f"acc={acc}")
