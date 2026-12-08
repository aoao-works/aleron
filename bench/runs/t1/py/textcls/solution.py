import torch
import torch.nn as nn
import torch.nn.functional as F


class TextNet(nn.Module):
    def __init__(self, vocab=50, dim=16, n_classes=3):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, x):
        h = self.norm(self.emb(x))
        h = h.mean(dim=1)
        return self.fc(h)


def main():
    torch.manual_seed(0)
    X = torch.randint(0, 50, (256, 12))

    torch.manual_seed(1)
    teacher = TextNet()
    with torch.no_grad():
        y = teacher(X).argmax(dim=1)

    torch.manual_seed(2)
    student = TextNet()
    opt = torch.optim.Adam(student.parameters(), lr=0.02)
    for step in range(300):
        opt.zero_grad()
        loss = F.cross_entropy(student(X), y)
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print(f"step {step} loss={loss.item():.4f}")

    with torch.no_grad():
        acc = (student(X).argmax(dim=1) == y).float().mean().item()
    print(f"label counts={torch.bincount(y, minlength=3).tolist()}")
    print(f"acc={acc:.4f}")


if __name__ == "__main__":
    main()
