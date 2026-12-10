from collections import Counter

import torch
import torch.nn as nn

PAD = 0
UNK = 1


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        lines = [ln.rstrip("\r\n") for ln in f]
    return [ln for ln in lines if ln.strip() != ""]


def parse(lines):
    labels, toks = [], []
    for ln in lines:
        parts = ln.split("\t", 1)
        labels.append(int(parts[0]))
        text = parts[1] if len(parts) > 1 else ""
        t = text.lower()
        if t.endswith("!"):
            t = t[:-1]
        toks.append([w for w in t.split(" ") if w != ""])
    return labels, toks


def encode(toks_list, vocab):
    out = []
    for toks in toks_list:
        ids = [vocab.get(w, UNK) for w in toks[:16]]
        ids += [PAD] * (16 - len(ids))
        out.append(ids)
    return torch.tensor(out, dtype=torch.long)


class Net(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32)
        self.out = nn.Linear(32, 2)

    def forward(self, x):
        return self.out(self.emb(x).mean(dim=1))


train_labels, train_toks = parse(read_lines("train.tsv"))
test_labels, test_toks = parse(read_lines("test.tsv"))

counts = Counter(w for toks in train_toks for w in toks)
vocab = {}
for w in sorted(counts):
    if counts[w] >= 2:
        vocab[w] = len(vocab) + 2
V = len(vocab) + 2

Xtr = encode(train_toks, vocab)
ytr = torch.tensor(train_labels, dtype=torch.long)
Xte = encode(test_toks, vocab)
yte = torch.tensor(test_labels, dtype=torch.long)

torch.manual_seed(0)
model = Net(V)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
n = Xtr.shape[0]

for epoch in range(20):
    perm = torch.randperm(n)
    for i in range(0, n, 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()

torch.save(model.state_dict(), "model.pt")

loaded = Net(V)
loaded.load_state_dict(torch.load("model.pt"))
model.eval()
loaded.eval()

with torch.no_grad():
    logits_trained = model(Xte)
    logits_loaded = loaded(Xte)
    reload_diff = (logits_trained - logits_loaded).abs().max().item()
    test_acc = (logits_loaded.argmax(dim=1) == yte).float().mean().item()

print(f"reload_diff={reload_diff}")
print(f"test_acc={test_acc}")
