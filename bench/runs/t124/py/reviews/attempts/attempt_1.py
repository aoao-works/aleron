from collections import Counter

import torch
import torch.nn as nn


def read(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            label, text = line.split("\t", 1)
            rows.append((int(label), text))
    return rows


def tokens(text):
    t = text.strip().lower()
    if t.endswith("!"):
        t = t[:-1]
    return t.split()


train_rows = read("train.tsv")
test_rows = read("test.tsv")

counts = Counter(w for _, text in train_rows for w in tokens(text))
vocab = {w: i + 2 for i, w in enumerate(sorted(w for w, c in counts.items() if c >= 2))}
PAD = 0
UNK = 1
VOCAB_SIZE = len(vocab) + 2


def encode(text):
    ids = [vocab.get(w, UNK) for w in tokens(text)][:16]
    ids += [PAD] * (16 - len(ids))
    return ids


Xtr = torch.tensor([encode(t) for _, t in train_rows], dtype=torch.long)
ytr = torch.tensor([l for l, _ in train_rows], dtype=torch.long)
Xte = torch.tensor([encode(t) for _, t in test_rows], dtype=torch.long)
yte = torch.tensor([l for l, _ in test_rows], dtype=torch.long)


class ReviewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, 32)
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


torch.manual_seed(0)
model = ReviewNet()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

n = len(Xtr)
for epoch in range(20):
    perm = torch.randperm(n)
    for i in range(0, n, 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    trained_logits = model(Xte)

torch.save(model.state_dict(), "model.pt")

torch.manual_seed(1)
loaded = ReviewNet()
loaded.load_state_dict(torch.load("model.pt", weights_only=True))
loaded.eval()

with torch.no_grad():
    loaded_logits = loaded(Xte)

reload_diff = (trained_logits - loaded_logits).abs().max().item()
test_acc = (loaded_logits.argmax(dim=1) == yte).float().mean().item()
print(f"reload_diff={reload_diff}")
print(f"test_acc={test_acc:.4f}")
