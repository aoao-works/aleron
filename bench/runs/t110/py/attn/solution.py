import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 30
DIM = 32
HEADS = 4
HEAD_DIM = 8
N_CLASSES = 3
SEQ = 10
N_ROWS = 256
STEPS = 300
LR = 0.01


class AttnNet(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.Embedding(VOCAB, DIM)
        self.q = nn.Linear(DIM, DIM)
        self.k = nn.Linear(DIM, DIM)
        self.v = nn.Linear(DIM, DIM)
        self.out = nn.Linear(DIM, DIM)
        self.norm = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, N_CLASSES)

    def forward(self, x):
        h = self.emb(x)  # [B, T, 32]
        B, T, _ = h.shape

        def split(t):
            return t.view(B, T, HEADS, HEAD_DIM).transpose(1, 2)  # [B, 4, T, 8]

        q = split(self.q(h))
        k = split(self.k(h))
        v = split(self.v(h))

        scores = q @ k.transpose(-2, -1) / math.sqrt(HEAD_DIM)  # [B, 4, T, T]
        weights = torch.softmax(scores, dim=-1)
        ctx = weights @ v  # [B, 4, T, 8]
        ctx = ctx.transpose(1, 2).reshape(B, T, DIM)  # [B, T, 32]

        y = self.norm(self.out(ctx) + h)
        logits = self.head(y.mean(dim=1))
        return logits, weights


def main():
    g = torch.Generator().manual_seed(0)
    X = torch.randint(0, VOCAB, (N_ROWS, SEQ), generator=g)

    teacher = AttnNet(seed=1)
    teacher.eval()
    with torch.no_grad():
        labels = teacher(X)[0].argmax(dim=1)

    student = AttnNet(seed=2)
    opt = torch.optim.Adam(student.parameters(), lr=LR)
    for _ in range(STEPS):
        opt.zero_grad()
        logits, _ = student(X)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        opt.step()

    student.eval()
    with torch.no_grad():
        logits, weights = student(X)
        acc = (logits.argmax(dim=1) == labels).float().mean().item()

    shape = list(weights.shape)
    print("attn_shape=[" + ", ".join(str(d) for d in shape) + "]")
    print(f"acc={acc:.4f}")


if __name__ == "__main__":
    main()
