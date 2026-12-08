import torch
import torch.nn as nn


def main():
    data_gen = torch.Generator().manual_seed(0)
    teacher_gen = torch.Generator().manual_seed(1)

    X = torch.randn(512, 20, generator=data_gen, dtype=torch.float32)
    W = torch.randn(20, 4, generator=teacher_gen, dtype=torch.float32)
    y = torch.argmax(X @ W, dim=1)

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(20, 32),
        nn.ReLU(),
        nn.Linear(32, 4),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for _ in range(300):
        optimizer.zero_grad()
        logits = model(X)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        preds = model(X).argmax(dim=1)
        acc = (preds == y).float().mean().item()

    print(f"acc={acc}")


if __name__ == "__main__":
    main()
