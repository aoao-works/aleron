import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 30
D = 32
N_HEADS = 4
HEAD_DIM = 8
T = 10
B = 256
N_CLASSES = 3
STEPS = 300
LR = 0.01


class AttnNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.wq = nn.Linear(D, D)
        self.wk = nn.Linear(D, D)
        self.wv = nn.Linear(D, D)
        self.wo = nn.Linear(D, D)
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, N_CLASSES)

    def forward(self, x, return_attn=False):
        h = self.emb(x)  # [B, T, D]
        b, t, _ = h.shape

        def split_heads(z):
            return z.view(b, t, N_HEADS, HEAD_DIM).transpose(1, 2)  # [B, H, T, dh]

        q = split_heads(self.wq(h))
        k = split_heads(self.wk(h))
        v = split_heads(self.wv(h))

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(HEAD_DIM)  # [B, H, T, T]
        weights = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(weights, v)  # [B, H, T, dh]
        merged = ctx.transpose(1, 2).contiguous().view(b, t, D)  # [B, T, D]

        out = self.norm(self.wo(merged) + h)
        logits = self.head(out.mean(dim=1))
        if return_attn:
            return logits, weights
        return logits


def main():
    gen = torch.Generator().manual_seed(0)
    X = torch.randint(0, VOCAB, (B, T), generator=gen)

    torch.manual_seed(1)
    teacher = AttnNet()
    teacher.eval()
    with torch.no_grad():
        y = teacher(X).argmax(dim=-1)

    torch.manual_seed(2)
    student = AttnNet()
    opt = torch.optim.Adam(student.parameters(), lr=LR)
    for _ in range(STEPS):
        logits = student(X)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    student.eval()
    with torch.no_grad():
        logits, weights = student(X, return_attn=True)
        pred = logits.argmax(dim=-1)
        acc = (pred == y).float().mean().item()

    print("attn_shape=" + str(list(weights.shape)))
    print(f"acc={acc:.4f}")


if __name__ == "__main__":
    main()
