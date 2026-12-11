import torch
import torch.nn as nn


def main():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(256, 8, generator=g)
    w_true = torch.randn(8, 1, generator=g)
    noise = torch.randn(256, 1, generator=g) * 0.1
    y = X @ w_true + noise

    torch.manual_seed(1)
    model = nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.MSELoss()

    for _ in range(300):
        opt.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        opt.step()

    with torch.no_grad():
        mse = loss_fn(model(X), y).item()
    print(f"mse={mse}")


main()
