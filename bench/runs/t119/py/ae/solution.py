import torch
import torch.nn as nn


def main():
    g = torch.Generator().manual_seed(0)
    Z = torch.randn(512, 4, generator=g)
    A = torch.randn(4, 32, generator=g)
    X = torch.tanh(Z @ A)
    C = torch.randn(4, 3, generator=g)
    y = (Z @ C).argmax(dim=1)

    torch.manual_seed(1)
    enc = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
    dec = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 32))
    mse = nn.MSELoss()

    # Phase 1: autoencoder pretraining.
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.01)
    for _ in range(500):
        opt.zero_grad()
        loss = mse(dec(enc(X)), X)
        loss.backward()
        opt.step()

    with torch.no_grad():
        recon = mse(dec(enc(X)), X).item()
    print(f"recon={recon}")

    # Phase 2: frozen encoder, train only the classification head.
    for p in enc.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        H = enc(X)

    torch.manual_seed(2)
    head = nn.Linear(4, 3)
    opt2 = torch.optim.Adam(head.parameters(), lr=0.05)
    ce = nn.CrossEntropyLoss()
    for _ in range(300):
        opt2.zero_grad()
        loss = ce(head(H), y)
        loss.backward()
        opt2.step()

    with torch.no_grad():
        acc = (head(H).argmax(dim=1) == y).float().mean().item()
    print(f"acc={acc}")


main()
