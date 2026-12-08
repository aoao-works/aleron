import torch
import torch.nn as nn

torch.manual_seed(0)

Z = torch.randn(512, 4)
A = torch.randn(4, 32)
X = torch.tanh(Z @ A)
C = torch.randn(4, 3)
y = torch.argmax(Z @ C, dim=1)

encoder = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
decoder = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 32))

opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.01)
mse = nn.MSELoss()
for _ in range(500):
    opt.zero_grad()
    loss = mse(decoder(encoder(X)), X)
    loss.backward()
    opt.step()

with torch.no_grad():
    recon = mse(decoder(encoder(X)), X).item()
print(f"recon={recon:.6f}")

for p in encoder.parameters():
    p.requires_grad_(False)
before = [p.clone() for p in encoder.parameters()]

with torch.no_grad():
    codes = encoder(X)

head = nn.Linear(4, 3)
opt2 = torch.optim.Adam(head.parameters(), lr=0.05)
ce = nn.CrossEntropyLoss()
for _ in range(300):
    opt2.zero_grad()
    loss = ce(head(codes), y)
    loss.backward()
    opt2.step()

assert all(torch.equal(a, b) for a, b in zip(before, encoder.parameters()))

with torch.no_grad():
    acc = (head(encoder(X)).argmax(dim=1) == y).float().mean().item()
print(f"acc={acc:.4f}")
