from collections import Counter

import torch
import torch.nn as nn

PAD, UNK = 0, 1
MAXLEN = 16


def read(path):
    labels, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            label, text = line.split("\t", 1)
            labels.append(int(label))
            texts.append(text)
    return labels, texts


def tokens(text):
    text = text.lower()
    if text.endswith("!"):
        text = text[:-1]
    return text.split()


train_labels, train_texts = read("train.tsv")
test_labels, test_texts = read("test.tsv")

train_tokens = [tokens(t) for t in train_texts]
counts = Counter(w for toks in train_tokens for w in toks)
vocab = {}
for toks in train_tokens:
    for w in toks:
        if counts[w] >= 2 and w not in vocab:
            vocab[w] = len(vocab) + 2
VOCAB_SIZE = len(vocab) + 2


def encode(toks):
    ids = [vocab.get(w, UNK) for w in toks[:MAXLEN]]
    ids += [PAD] * (MAXLEN - len(ids))
    return ids


Xtr = torch.tensor([encode(t) for t in train_tokens], dtype=torch.long)
ytr = torch.tensor(train_labels, dtype=torch.long)
Xte = torch.tensor([encode(tokens(t)) for t in test_texts], dtype=torch.long)
yte = torch.tensor(test_labels, dtype=torch.long)


class ReviewNet(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32)
        self.head = nn.Linear(32, 2)

    def forward(self, x):
        return self.head(self.emb(x).mean(dim=1))


torch.manual_seed(0)
model = ReviewNet(VOCAB_SIZE)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

n = Xtr.shape[0]
for epoch in range(20):
    perm = torch.randperm(n)
    for start in range(0, n, 32):
        idx = perm[start:start + 32]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    trained_logits = model(Xte)

torch.save(model.state_dict(), "model.pt")

loaded = ReviewNet(VOCAB_SIZE)
loaded.load_state_dict(torch.load("model.pt", weights_only=True))
loaded.eval()

with torch.no_grad():
    loaded_logits = loaded(Xte)
    reload_diff = (trained_logits - loaded_logits).abs().max().item()
    test_acc = (loaded_logits.argmax(dim=1) == yte).float().mean().item()

print(f"reload_diff={reload_diff}")
print(f"test_acc={test_acc}")
