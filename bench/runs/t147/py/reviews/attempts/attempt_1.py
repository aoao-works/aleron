from collections import Counter

import torch
import torch.nn as nn

PAD = 0
UNK = 1
SEQ_LEN = 16


def read_tsv(path):
    labels, texts = [], []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\r\n')
            if not line.strip():
                continue
            label, text = line.split('\t', 1)
            labels.append(int(label))
            texts.append(text)
    return labels, texts


def tokenize(text):
    text = text.strip().lower()
    if text.endswith('!'):
        text = text[:-1]
    return text.split()


class ReviewNet(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32)
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


train_labels, train_texts = read_tsv('train.tsv')
test_labels, test_texts = read_tsv('test.tsv')
train_tok = [tokenize(t) for t in train_texts]
test_tok = [tokenize(t) for t in test_texts]

counts = Counter(w for toks in train_tok for w in toks)
vocab = {}
for w, c in counts.items():
    if c >= 2:
        vocab[w] = len(vocab) + 2
vocab_size = len(vocab) + 2


def encode(toks):
    ids = [vocab.get(w, UNK) for w in toks[:SEQ_LEN]]
    ids += [PAD] * (SEQ_LEN - len(ids))
    return ids


Xtr = torch.tensor([encode(t) for t in train_tok], dtype=torch.long)
ytr = torch.tensor(train_labels, dtype=torch.long)
Xte = torch.tensor([encode(t) for t in test_tok], dtype=torch.long)
yte = torch.tensor(test_labels, dtype=torch.long)

torch.manual_seed(0)
model = ReviewNet(vocab_size)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(20):
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()

model.eval()
with torch.no_grad():
    trained_logits = model(Xte)

torch.save(model.state_dict(), 'model.pt')

loaded = ReviewNet(vocab_size)
loaded.load_state_dict(torch.load('model.pt'))
loaded.eval()
with torch.no_grad():
    loaded_logits = loaded(Xte)
    reload_diff = (trained_logits - loaded_logits).abs().max().item()
    pred = loaded_logits.argmax(dim=1)
    test_acc = (pred == yte).float().mean().item()

print(f"reload_diff={reload_diff}")
print(f"test_acc={test_acc}")
