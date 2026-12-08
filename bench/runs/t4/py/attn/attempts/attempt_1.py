import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttnNet(nn.Module):
    def __init__(self, d_model=32, n_heads=4, n_classes=3, vocab=30):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.embed = nn.Embedding(vocab, d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        self.last_attn = None

    def forward(self, x):
        h = self.embed(x)  # [B, T, 32]
        B, T, _ = h.shape

        def split(t):
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # [B, 4, T, 8]

        q = split(self.q_proj(h))
        k = split(self.k_proj(h))
        v = split(self.v_proj(h))

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)  # [B, 4, T, T]
        attn = F.softmax(scores, dim=-1)
        self.last_attn = attn
        ctx = attn @ v  # [B, 4, T, 8]
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, self.d_model)

        y = self.out_proj(ctx) + h
        y = self.norm(y)
        y = y.mean(dim=1)
        return self.head(y)


def main():
    torch.manual_seed(0)
    X = torch.randint(0, 30, (256, 10))

    teacher = AttnNet()
    torch.manual_seed(1234)
    teacher = AttnNet()
    teacher.eval()
    with torch.no_grad():
        y = teacher(X).argmax(dim=-1)

    torch.manual_seed(42)
    student = AttnNet()
    opt = torch.optim.Adam(student.parameters(), lr=0.01)
    for _ in range(300):
        opt.zero_grad()
        logits = student(X)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()

    with torch.no_grad():
        logits = student(X)
        attn = student.last_attn
        acc = (logits.argmax(dim=-1) == y).float().mean().item()

    print(f"attn_shape=[{attn.shape[0]}, {attn.shape[1]}, {attn.shape[2]}, {attn.shape[3]}]")
    print(f"acc={acc:.4f}")


if __name__ == "__main__":
    main()
