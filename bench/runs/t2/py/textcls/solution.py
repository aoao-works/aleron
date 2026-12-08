import torch
import torch.nn as nn
import torch.nn.functional as F


class TextNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(50, 16)
        self.norm = nn.LayerNorm(16)
        self.head = nn.Linear(16, 3)

    def forward(self, x):
        h = self.norm(self.embed(x))  # (B, T, 16)
        h = h.mean(dim=1)             # mean over sequence dimension
        return self.head(h)


def main():
    gen = torch.Generator().manual_seed(0)
    X = torch.randint(0, 50, (256, 12), generator=gen)

    torch.manual_seed(1)
    teacher = TextNet()
    teacher.eval()
    with torch.no_grad():
        y = teacher(X).argmax(dim=1)

    torch.manual_seed(2)
    student = TextNet()
    opt = torch.optim.Adam(student.parameters(), lr=0.02)

    for _ in range(300):
        opt.zero_grad()
        loss = F.cross_entropy(student(X), y)
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred = student(X).argmax(dim=1)
        acc = (pred == y).float().mean().item()

    print(f"acc={acc:.4f}")


if __name__ == "__main__":
    main()
