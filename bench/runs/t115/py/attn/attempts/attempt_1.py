import math

import torch
import torch.nn as nn


class AttnNet(nn.Module):
    def __init__(self, vocab=30, dim=32, heads=4, classes=3):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.embed = nn.Embedding(vocab, dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.ln = nn.LayerNorm(dim)
        self.cls = nn.Linear(dim, classes)
        self.last_attn = None

    def forward(self, ids):
        h = self.embed(ids)                      # [B, T, 32]
        b, t, d = h.shape

        def split(z):                            # [B, T, 32] -> [B, 4, T, 8]
            return z.view(b, t, self.heads, self.head_dim).transpose(1, 2)

        q, k, v = split(self.q(h)), split(self.k(h)), split(self.v(h))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        w = torch.softmax(scores, dim=-1)        # [B, 4, T, T]
        self.last_attn = w
        ctx = (w @ v).transpose(1, 2).reshape(b, t, d)
        y = self.ln(self.out(ctx) + h)
        return self.cls(y.mean(dim=1))


def main():
    torch.manual_seed(42)
    X = torch.randint(0, 30, (256, 10))

    torch.manual_seed(0)
    teacher = AttnNet()
    teacher.eval()
    with torch.no_grad():
        labels = teacher(X).argmax(dim=1)

    torch.manual_seed(1)
    student = AttnNet()
    opt = torch.optim.Adam(student.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(300):
        loss = loss_fn(student(X), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()

    student.eval()
    with torch.no_grad():
        logits = student(X)
        shape = list(student.last_attn.shape)
        acc = (logits.argmax(dim=1) == labels).float().mean().item()
    print(f"attn_shape=[{', '.join(str(d) for d in shape)}]")
    print(f"acc={acc:.4f}")


if __name__ == "__main__":
    main()
